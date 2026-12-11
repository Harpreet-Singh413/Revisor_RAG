import argparse
import csv
import gc
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from tokenizers import Tokenizer


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not QDRANT_URL:
    raise ValueError("QDRANT_URL is not set in environment or .env")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not set in environment or .env")

COLLECTION_NAME = "dsa_Kb"
EMBEDDING_SIZE = 384
DATA_PATH = BASE_DIR / "data" / "transcripts.jsonl"
MANIFEST_PATH = BASE_DIR / "data" / "manifest.csv"
GROQ_MODEL = "openai/gpt-oss-120b"

MIN_DENSE_SCORE = 0.25
MIN_TITLE_SCORE = 0.15
MIN_LEX_SCORE = 0.12

class OnnxMiniLMEmbedder:
    """Lightweight PyTorch-free ONNX embedder matching sentence-transformers/all-MiniLM-L6-v2."""

    def __init__(self, repo_id: str = "sentence-transformers/all-MiniLM-L6-v2"):
        model_path = hf_hub_download(repo_id=repo_id, filename="onnx/model.onnx")
        tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")

        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=256)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.uses_token_type_ids = any(
            inp.name == "token_type_ids" for inp in self.session.get_inputs()
        )

    def encode(
        self,
        texts: str | list[str],
        batch_size: int = 64,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        single = isinstance(texts, str)
        items = [texts] if single else texts
        outputs = []

        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            encs = self.tokenizer.encode_batch(batch)
            input_ids = np.array([e.ids for e in encs], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)

            feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
            if self.uses_token_type_ids:
                feeds["token_type_ids"] = np.array(
                    [e.type_ids for e in encs], dtype=np.int64
                )

            token_embeddings = self.session.run(None, feeds)[0]
            mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
            summed = np.sum(token_embeddings * mask, axis=1)
            counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
            pooled = summed / counts
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            outputs.append(pooled / np.clip(norms, a_min=1e-9, a_max=None))

        vectors = np.vstack(outputs) if outputs else np.empty((0, EMBEDDING_SIZE), dtype=np.float32)
        return vectors[0] if single else vectors


client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout=120,
)
em_model = OnnxMiniLMEmbedder()
groq_client = Groq(api_key=GROQ_API_KEY, timeout=30.0)


def format_timestamp(seconds: int) -> str:
    """Format seconds as HH:MM:SS when >= 1 hour, otherwise MM:SS."""
    seconds = max(0, int(seconds))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    if hours:
        return f"{hours:02}:{minutes:02}:{secs:02}"
    return f"{minutes:02}:{secs:02}"


def load_transcript_data(
    path: Path = DATA_PATH, include_segments: bool = False
) -> list[dict]:
    """Load chunk records from transcripts.jsonl, optionally dropping segments to save RAM."""
    if not path.exists():
        raise FileNotFoundError(f"Transcript file not found: {path}")
    records = []
    with open(path, "rb") as file:
        while True:
            offset = file.tell()
            raw = file.readline()
            if not raw:
                break
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            item = json.loads(line)
            item["offset"] = offset
            if not include_segments:
                item["metadata"].pop("segments", None)
            records.append(item)
    return records


def load_chunk_segments(offset: int, path: Path = DATA_PATH) -> list[dict]:
    """Read caption segments for a single chunk lazily from transcripts.jsonl."""
    with open(path, "rb") as file:
        file.seek(offset)
        raw = file.readline()
    if not raw:
        return []
    return json.loads(raw.decode("utf-8"))["metadata"].get("segments", [])


def build_embed_text(item: dict) -> str:
    """Include video title alongside spoken transcript text for embedding."""
    title = item["metadata"]["video_title"]
    return f"Title: {title}\nTranscript: {item['text']}"


def ingest_data(records: list[dict] | None = None, recreate: bool = False) -> None:
    """Embed chunks (with titles) and upload them to Qdrant."""
    if records is None or (records and "segments" not in records[0]["metadata"]):
        records = load_transcript_data(include_segments=True)

    if recreate and client.collection_exists(COLLECTION_NAME):
        print(f"Deleting existing collection: {COLLECTION_NAME}")
        client.delete_collection(COLLECTION_NAME)

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_SIZE, distance=Distance.COSINE),
        )
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="video_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        print(f"Created collection: {COLLECTION_NAME}")

    documents = [build_embed_text(item) for item in records]
    vectors = em_model.encode(documents, batch_size=64, show_progress_bar=True)

    points = []
    for i, embedding in enumerate(vectors):
        meta = records[i]["metadata"]
        points.append(
            PointStruct(
                id=i + 1,
                vector=embedding.tolist(),
                payload={
                    "text": records[i]["text"],
                    "video_id": meta["video_id"],
                    "video_title": meta["video_title"],
                    "video_order": meta.get("video_order"),
                    "video_url": meta["video_url"],
                    "chunk_index": meta["chunk_index"],
                    "start_time": meta["start_time"],
                    "end_time": meta["end_time"],
                    "youtube_url": meta["youtube_url"],
                    "start_timestamp": meta["start_timestamp"],
                    "segments": meta["segments"],
                },
            )
        )

    batch_size = 64
    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[i : i + batch_size],
            wait=True,
        )
        print(f"Uploaded {min(i + batch_size, len(points))}/{len(points)}")


class TranscriptIndex:
    """In-memory video catalog and lexical TF-IDF index paired with Qdrant dense search."""

    def __init__(self, records: list[dict]):
        self.records = records
        self.chunks_by_video: dict[str, list[dict]] = {}
        self.record_indices_by_video: dict[str, list[int]] = {}
        self.video_meta: dict[str, dict] = {}

        for idx, item in enumerate(records):
            meta = item["metadata"]
            vid = meta["video_id"]
            self.chunks_by_video.setdefault(vid, []).append(item)
            self.record_indices_by_video.setdefault(vid, []).append(idx)
            if vid not in self.video_meta:
                self.video_meta[vid] = {
                    "video_id": vid,
                    "video_title": meta["video_title"],
                    "video_url": meta["video_url"],
                    "video_order": meta.get("video_order", 0),
                }

        for vid in self.chunks_by_video:
            self.chunks_by_video[vid].sort(key=lambda c: c["metadata"]["chunk_index"])

        self.video_ids = list(self.video_meta.keys())
        title_corpus = [self.video_meta[vid]["video_title"] for vid in self.video_ids]
        self.title_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), stop_words="english", sublinear_tf=True, dtype=np.float32
        )
        self.title_matrix = self.title_vectorizer.fit_transform(title_corpus)

        chunk_corpus = [
            f"{item['metadata']['video_title']} {item['text']}" for item in records
        ]
        self.chunk_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            min_df=2,
            dtype=np.float32,
        )
        self.chunk_matrix = self.chunk_vectorizer.fit_transform(chunk_corpus)
        del chunk_corpus, title_corpus
        gc.collect()

    def top_lex_chunks_in_video(self, query: str, video_id: str, limit: int = 4) -> list[int]:
        """Return top lexical TF-IDF chunk_index values within a single video."""
        rec_indices = self.record_indices_by_video.get(video_id, [])
        if not rec_indices:
            return []
        q_vec = self.chunk_vectorizer.transform([query])
        sims = linear_kernel(q_vec, self.chunk_matrix[rec_indices]).ravel()
        ranked = sims.argsort()[::-1][:limit]
        return [
            self.records[rec_indices[pos]]["metadata"]["chunk_index"]
            for pos in ranked
            if sims[pos] > 0
        ]

    def retrieve_candidate_videos(self, query: str, dense_k: int = 25, max_videos: int = 6) -> list[dict]:
        """Combine Qdrant dense search, lexical chunk TF-IDF, and title TF-IDF per video."""
        v_query = em_model.encode(query)
        dense_hits = client.query_points(
            collection_name=COLLECTION_NAME,
            query=v_query,
            limit=dense_k,
            with_payload=True,
        ).points

        q_title_vec = self.title_vectorizer.transform([query])
        title_sims = linear_kernel(q_title_vec, self.title_matrix).ravel()
        title_score_by_vid = {
            vid: float(title_sims[idx]) for idx, vid in enumerate(self.video_ids)
        }

        q_chunk_vec = self.chunk_vectorizer.transform([query])
        chunk_sims = linear_kernel(q_chunk_vec, self.chunk_matrix).ravel()
        top_lex_indices = chunk_sims.argsort()[::-1][:dense_k]

        candidates: dict[str, dict] = {}

        def ensure_candidate(vid: str) -> dict:
            if vid not in candidates:
                meta = self.video_meta[vid]
                candidates[vid] = {
                    **meta,
                    "best_dense": 0.0,
                    "best_lex": 0.0,
                    "title_sim": title_score_by_vid.get(vid, 0.0),
                    "dense_hits": 0,
                    "snippets": {},
                }
            return candidates[vid]

        for hit in dense_hits:
            payload = hit.payload
            vid = payload.get("video_id")
            if not vid or vid not in self.video_meta:
                continue
            cand = ensure_candidate(vid)
            cand["best_dense"] = max(cand["best_dense"], float(hit.score))
            cand["dense_hits"] += 1
            cidx = payload["chunk_index"]
            cand["snippets"].setdefault(
                cidx,
                {
                    "chunk_index": cidx,
                    "start_timestamp": payload["start_timestamp"],
                    "text": payload["text"],
                    "score": float(hit.score),
                },
            )

        for idx in top_lex_indices:
            lex_score = float(chunk_sims[idx])
            if lex_score <= 0:
                continue
            item = self.records[idx]
            meta = item["metadata"]
            vid = meta["video_id"]
            cand = ensure_candidate(vid)
            cand["best_lex"] = max(cand["best_lex"], lex_score)
            cidx = meta["chunk_index"]
            cand["snippets"].setdefault(
                cidx,
                {
                    "chunk_index": cidx,
                    "start_timestamp": meta["start_timestamp"],
                    "text": item["text"],
                    "score": lex_score,
                },
            )

        # Also include top title matches even if ASR garbled the spoken words.
        top_title_indices = title_sims.argsort()[::-1][:5]
        for idx in top_title_indices:
            if title_sims[idx] < MIN_TITLE_SCORE:
                continue
            vid = self.video_ids[idx]
            cand = ensure_candidate(vid)
            if not cand["snippets"] and self.chunks_by_video[vid]:
                first_chunk = self.chunks_by_video[vid][0]
                cand["snippets"][0] = {
                    "chunk_index": 0,
                    "start_timestamp": first_chunk["metadata"]["start_timestamp"],
                    "text": first_chunk["text"],
                    "score": float(title_sims[idx]),
                }

        ranked = []
        for cand in candidates.values():
            if (
                cand["best_dense"] < MIN_DENSE_SCORE
                and cand["title_sim"] < MIN_TITLE_SCORE
                and cand["best_lex"] < MIN_LEX_SCORE
            ):
                continue
            multi_bonus = 0.04 * min(cand["dense_hits"], 4)
            combined = (
                cand["best_dense"]
                + 0.45 * cand["title_sim"]
                + 0.25 * cand["best_lex"]
                + multi_bonus
            )
            cand["combined_score"] = combined
            ordered_snips = sorted(
                cand["snippets"].values(), key=lambda s: s["score"], reverse=True
            )[:2]
            cand["top_snippets"] = ordered_snips
            ranked.append(cand)

        ranked.sort(key=lambda c: c["combined_score"], reverse=True)
        return ranked[:max_videos]


def call_llm_json(system_prompt: str, user_prompt: str) -> dict | None:
    """Call Groq chat completions with JSON output and return parsed dict or None."""
    try:
        res = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        return json.loads(res.choices[0].message.content)
    except Exception as exc:
        print(f"Groq LLM error: {type(exc).__name__}: {exc}")
        return None


def select_video(query: str, candidates: list[dict]) -> dict | None:
    """Ask the LLM to pick the candidate video that actually teaches the query, or None."""
    if not candidates:
        return None

    blocks = []
    by_id = {}
    for cand in candidates:
        vid = cand["video_id"]
        by_id[vid] = cand
        snips = "\n".join(
            f"    - [{s['start_timestamp']}] {s['text'][:220]}"
            for s in cand["top_snippets"]
        )
        blocks.append(
            f"video_id: {vid}\n"
            f"title: {cand['video_title']}\n"
            f"snippets:\n{snips}"
        )

    candidate_text = "\n\n".join(blocks)
    sys_prompt = f"""You are matching a student's DSA query to the right lecture video from candidates.
Pick the single video that ACTUALLY teaches or solves the queried concept/problem.
Rules:
- Prefer the dedicated video for that problem/algorithm over a later video that only mentions it in passing.
- If the query asks for a specific topic or problem that NONE of the candidate videos actually cover (for example, the right video is missing from the candidates), return null.
Return JSON only: {{"video_id": "<video_id or null>"}}

Candidates:
{candidate_text}"""

    data = call_llm_json(sys_prompt, query)
    if not data:
        return candidates[0]

    chosen_id = data.get("video_id")
    if chosen_id is None or str(chosen_id).lower() == "null":
        return None
    return by_id.get(chosen_id)


def select_start_chunk(query: str, video_id: str, video_chunks: list[dict]) -> int:
    """Stage 1: pre-filter top chunks in the chosen video, expand neighbors, and pick start chunk."""
    v_query = em_model.encode(query)
    dense_in_video = client.query_points(
        collection_name=COLLECTION_NAME,
        query=v_query,
        query_filter=Filter(
            must=[FieldCondition(key="video_id", match=MatchValue(value=video_id))]
        ),
        limit=6,
        with_payload=True,
    ).points

    seed_indices = []
    for hit in dense_in_video:
        cidx = hit.payload.get("chunk_index")
        if isinstance(cidx, int) and 0 <= cidx < len(video_chunks) and cidx not in seed_indices:
            seed_indices.append(cidx)

    for cidx in index.top_lex_chunks_in_video(query, video_id, limit=4):
        if 0 <= cidx < len(video_chunks) and cidx not in seed_indices:
            seed_indices.append(cidx)

    if not seed_indices:
        seed_indices = [1 if len(video_chunks) > 1 else 0]

    # Expand each seed chunk by +-1 neighbor so the LLM sees where a section begins.
    selected_indices = set()
    for cidx in seed_indices:
        for offset in (-1, 0, 1):
            neighbor = cidx + offset
            if 0 <= neighbor < len(video_chunks):
                selected_indices.add(neighbor)

    ordered_indices = sorted(selected_indices)[:18]
    outline_lines = []
    for idx in ordered_indices:
        chunk = video_chunks[idx]
        meta = chunk["metadata"]
        text = chunk["text"].replace("\n", " ")
        outline_lines.append(
            f"{idx}: [{meta['start_timestamp']} - {meta['end_timestamp']}] {text}"
        )

    outline = "\n".join(outline_lines)
    sys_prompt = f"""You are given relevant chronological chunks from the lecture video: "{video_chunks[0]['metadata']['video_title']}".
Find the chunk number where the speaker STARTS actually explaining, deriving, or coding: "{query}".
Rules:
- Skip channel intros, greetings, previous-video recaps, and agenda previews ("in this video we will learn...").
- If the query asks for a specific part (like "optimal approach" or "time complexity"), pick where THAT part starts, not an earlier unrelated section or final wrap-up sentence.
- Return JSON only: {{"chunk": <number>}}

{outline}"""

    data = call_llm_json(sys_prompt, query)
    if data and "chunk" in data:
        try:
            cidx = int(data["chunk"])
            if 0 <= cidx < len(video_chunks):
                return cidx
        except (TypeError, ValueError):
            pass

    return seed_indices[0]


def locate_exact_line(query: str, video_chunks: list[dict], center_idx: int) -> tuple[int, str]:
    """Stage 2: pick the exact transcript line within the chosen chunk window."""
    start_idx = max(0, center_idx - 1)
    end_idx = min(len(video_chunks), center_idx + 2)
    window = video_chunks[start_idx:end_idx]

    lines = [
        seg
        for chunk in window
        for seg in load_chunk_segments(chunk["offset"])
    ]
    if not lines:
        fallback_chunk = video_chunks[center_idx]
        return int(fallback_chunk["metadata"]["start_time"]), fallback_chunk["text"][:150]

    numbered = "\n".join(
        f"{i}: [{format_timestamp(s['t'])}] {s['text']}" for i, s in enumerate(lines)
    )
    sys_prompt = f"""You are given numbered transcript lines from a lecture video.
Find the line where the speaker STARTS actually explaining or defining: "{query}".
Ignore greetings, intros ("in this video we will learn..."), and passing mentions.
Return JSON only: {{"line": <number>, "description": "<one concise sentence summarizing what is explained, grounded only in the transcript>"}}

{numbered}"""

    data = call_llm_json(sys_prompt, query)
    if data:
        try:
            line_idx = int(data["line"])
            if 0 <= line_idx < len(lines):
                return int(lines[line_idx]["t"]), str(data.get("description", "")).strip()
        except (TypeError, ValueError):
            pass

    fallback_chunk = video_chunks[center_idx]
    return int(fallback_chunk["metadata"]["start_time"]), fallback_chunk["text"][:150]


def ensure_collection_ready(force_reingest: bool = False) -> None:
    """Ingest only when explicitly requested or when Qdrant collection is missing/empty."""
    if force_reingest:
        ingest_data(recreate=True)
        return

    if not client.collection_exists(COLLECTION_NAME):
        ingest_data(recreate=False)
        return

    info = client.get_collection(COLLECTION_NAME)
    if (info.points_count or 0) == 0:
        ingest_data(recreate=False)


records = load_transcript_data(include_segments=False)
if __name__ != "__main__":
    ensure_collection_ready(force_reingest=False)
index = TranscriptIndex(records)


class Answer(BaseModel):
    found: bool
    query: str
    description: str | None = None
    video_id: str | None = None
    video_title: str | None = None
    video_url: str | None = None
    timestamp: str | None = None
    seconds: int | None = None
    score: float | None = None


class AskRequest(BaseModel):
    query: str


def load_manifest_rows(path: Path = MANIFEST_PATH) -> list[dict]:
    """Load playlist extraction status rows from manifest.csv if available."""
    if not path.exists():
        return [
            {
                "video_order": str(meta.get("video_order", 0)),
                "video_id": vid,
                "title": meta["video_title"],
                "url": meta["video_url"],
                "status": "success",
                "chunks": str(len(index.chunks_by_video.get(vid, []))),
            }
            for vid, meta in index.video_meta.items()
        ]
    with open(path, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


app = FastAPI(title="Revisor RAG API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    rows = load_manifest_rows()
    return {
        "status": "ok",
        "indexed_videos": len(index.video_meta),
        "total_chunks": len(records),
        "total_playlist_videos": len(rows),
    }


@app.get("/videos")
def list_videos():
    rows = load_manifest_rows()
    indexed_ids = set(index.video_meta.keys())
    videos = []
    for row in rows:
        vid = row.get("video_id", "")
        videos.append(
            {
                "video_order": int(row.get("video_order") or 0),
                "video_id": vid,
                "title": row.get("title", ""),
                "url": row.get("url", ""),
                "indexed": vid in indexed_ids,
                "chunks": int(row.get("chunks") or 0),
            }
        )
    videos.sort(key=lambda v: v["video_order"])
    return {"videos": videos}


@app.post("/ask", response_model=Answer)
def search_vid(question: AskRequest):
    candidates = index.retrieve_candidate_videos(question.query)
    chosen = select_video(question.query, candidates)
    if not chosen:
        return Answer(found=False, query=question.query)

    video_chunks = index.chunks_by_video[chosen["video_id"]]
    center_idx = select_start_chunk(question.query, chosen["video_id"], video_chunks)
    start_sec, description = locate_exact_line(question.query, video_chunks, center_idx)
    seconds = max(0, start_sec - 2)  # 2s lead-in

    return Answer(
        found=True,
        query=question.query,
        description=description,
        video_id=chosen["video_id"],
        video_title=chosen["video_title"],
        video_url=f'{chosen["video_url"]}&t={seconds}s',
        timestamp=format_timestamp(seconds),
        seconds=seconds,
        score=round(chosen["combined_score"], 3),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reingest",
        action="store_true",
        help="Rebuild the Qdrant collection with title-enriched embeddings.",
    )
    args = parser.parse_args()
    ensure_collection_ready(force_reingest=args.reingest)
