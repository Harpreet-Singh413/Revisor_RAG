import argparse
import csv
import json
import random
import re
import time
from pathlib import Path

from tqdm import tqdm
from yt_dlp import YoutubeDL
from youtube_transcript_api import YouTubeTranscriptApi


PLAYLIST_URL = (
    "https://youtube.com/playlist?"
    "list=PLgUwDviBIf0oF6QL8m22w1hIDC1vJ_BHz"
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data"
CHUNK_DURATION = 40
MAX_CHARS = 700


def format_timestamp(seconds):
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    if hours:
        return f"{hours:02}:{minutes:02}:{secs:02}"

    return f"{minutes:02}:{secs:02}"


def clean_filename(text):
    text = re.sub(r'[\\/*?:"<>|]', "", text)
    return re.sub(r"\s+", "_", text)[:80]


def get_playlist_videos(url, limit=None):
    options = {
        "extract_flat": "in_playlist",
        "quiet": True,
        "ignoreerrors": True,
        "skip_download": True,
    }

    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info:
        raise RuntimeError("Could not read playlist.")

    entries = info.get("entries", [])
    videos = []

    for entry in entries:
        if not entry:
            continue

        video_id = entry.get("id")
        if not video_id:
            continue

        videos.append({
            "video_id": video_id,
            "title": entry.get("title", "Untitled"),
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "video_order": len(videos) + 1,
        })

    if limit:
        videos = videos[:limit]

    return info.get("title", "YouTube Playlist"), videos


def fetch_transcript(api, video_id, retries=2, base_delay=3.0):
    last_error = None
    for attempt in range(retries + 1):
        try:
            transcript = api.fetch(video_id, languages=["en"])
            captions = []
            for item in transcript:
                text = item.text.strip()
                if not text:
                    continue
                captions.append({
                    "text": text,
                    "start": float(item.start),
                    "duration": float(item.duration),
                })
            return captions
        except Exception as err:
            last_error = err
            msg = str(err).lower()
            is_rate_limit = "ipblocked" in type(err).__name__.lower() or "blocking requests" in msg or "429" in msg
            if attempt < retries and is_rate_limit:
                time.sleep(base_delay * (2 ** attempt) + random.uniform(0.5, 1.5))
                continue
            raise
    raise last_error


def create_chunks(captions, video, playlist_name):
    chunks = []
    current = []
    chunk_start = None

    for caption in captions:
        start = caption["start"]
        end = start + caption["duration"]

        if chunk_start is None:
            chunk_start = start

        current_text = " ".join(item["text"] for item in current)

        # Flush before adding a caption that exceeds our target.
        if current and (
            end - chunk_start > CHUNK_DURATION
            or len(current_text) + len(caption["text"]) > MAX_CHARS
        ):
            chunks.append(build_chunk(current, video, playlist_name, len(chunks)))
            current = []
            chunk_start = start

        current.append(caption)

    if current:
        chunks.append(build_chunk(current, video, playlist_name, len(chunks)))

    return chunks


def build_chunk(captions, video, playlist_name, index):
    start = captions[0]["start"]
    last = captions[-1]
    end = last["start"] + last["duration"]
    text = " ".join(caption["text"] for caption in captions)

    return {
        "id": f'{video["video_id"]}_chunk_{index:04}',
        "text": text,
        "metadata": {
            "playlist_name": playlist_name,
            "playlist_id": PLAYLIST_URL.split("list=")[1].split("&")[0],
            "video_id": video["video_id"],
            "video_title": video["title"],
            "video_order": video["video_order"],
            "video_url": video["url"],
            "youtube_url": f'{video["url"]}&t={int(start)}s',
            "chunk_index": index,
            "start_time": round(start, 2),
            "end_time": round(end, 2),
            "start_timestamp": format_timestamp(start),
            "end_timestamp": format_timestamp(end),
            "segments": [
                {"t": int(c["start"]), "text": c["text"]}
                for c in captions
            ],
            "language": "en",
            "source": "youtube_transcript",
        },
    }


def load_existing_data(jsonl_path, manifest_path):
    """Load already-succeeded video IDs, manifest rows, and chunks when resuming."""
    existing_chunks = []
    existing_manifest = {}
    succeeded_ids = set()

    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing_manifest[row["video_id"]] = row
                if row.get("status") == "success":
                    succeeded_ids.add(row["video_id"])

    if jsonl_path.exists():
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                chunk = json.loads(line)
                vid = chunk["metadata"]["video_id"]
                if vid in succeeded_ids:
                    existing_chunks.append(chunk)

    present_ids = {c["metadata"]["video_id"] for c in existing_chunks}
    return existing_chunks, present_ids, existing_manifest


def write_manifest(manifest_path, rows):
    fieldnames = [
        "video_order",
        "video_id",
        "title",
        "url",
        "status",
        "chunks",
        "error",
    ]
    with open(manifest_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of videos for testing.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep existing successful transcripts and only retry missing/failed videos.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Seconds to pause between transcript requests to avoid IP rate limits.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Retries on transient rate-limit errors.",
    )
    parser.add_argument(
        "--stop-after-blocks",
        type=int,
        default=5,
        help="Stop early after this many consecutive IP block errors.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    jsonl_path = OUTPUT_DIR / "transcripts.jsonl"
    manifest_path = OUTPUT_DIR / "manifest.csv"

    playlist_name, videos = get_playlist_videos(PLAYLIST_URL, args.limit)
    print(f"\nPlaylist: {playlist_name}")
    print(f"Videos found: {len(videos)}")

    if not videos:
        print("No videos found.")
        return

    existing_chunks = []
    succeeded_ids = set()
    manifest_rows = {}
    if args.resume:
        existing_chunks, succeeded_ids, manifest_rows = load_existing_data(
            jsonl_path, manifest_path
        )
        print(
            f"Resuming: {len(succeeded_ids)} videos already extracted "
            f"({len(existing_chunks)} chunks)."
        )

    chunks_by_vid = {}
    for chunk in existing_chunks:
        vid = chunk["metadata"]["video_id"]
        chunks_by_vid.setdefault(vid, []).append(chunk)

    api = YouTubeTranscriptApi()
    successful = 0
    failed = 0
    consecutive_blocks = 0

    with open(jsonl_path, "w", encoding="utf-8") as jsonl_file:
        for chunk in existing_chunks:
            jsonl_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        jsonl_file.flush()

        for video in tqdm(videos, desc="Extracting videos"):
            vid = video["video_id"]
            if vid in succeeded_ids:
                successful += 1
                manifest_rows[vid] = {
                    **video,
                    "status": "success",
                    "chunks": len(chunks_by_vid.get(vid, [])),
                    "error": "",
                }
                continue

            if args.stop_after_blocks and consecutive_blocks >= args.stop_after_blocks:
                failed += 1
                manifest_rows[vid] = {
                    **video,
                    "status": "failed",
                    "chunks": 0,
                    "error": "Skipped after consecutive IP blocks; rerun with --resume later.",
                }
                continue

            try:
                captions = fetch_transcript(api, vid, retries=args.retries)
                if not captions:
                    raise ValueError("Empty transcript")

                chunks = create_chunks(captions, video, playlist_name)
                for chunk in chunks:
                    jsonl_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                jsonl_file.flush()

                successful += 1
                consecutive_blocks = 0
                manifest_rows[vid] = {
                    **video,
                    "status": "success",
                    "chunks": len(chunks),
                    "error": "",
                }
                print(f'\n[OK] {video["title"]}: {len(chunks)} chunks')
            except Exception as error:
                failed += 1
                err_str = str(error)
                if "ipblocked" in type(error).__name__.lower() or "blocking requests" in err_str.lower():
                    consecutive_blocks += 1
                else:
                    consecutive_blocks = 0

                manifest_rows[vid] = {
                    **video,
                    "status": "failed",
                    "chunks": 0,
                    "error": err_str[:300],
                }
                print(f'\n[FAILED] {video["title"]}: {error}')

            ordered_rows = sorted(
                manifest_rows.values(),
                key=lambda r: int(r["video_order"]),
            )
            write_manifest(manifest_path, ordered_rows)

            if args.delay > 0:
                time.sleep(args.delay + random.uniform(0, 0.75))

    ordered_rows = sorted(
        manifest_rows.values(),
        key=lambda r: int(r["video_order"]),
    )
    write_manifest(manifest_path, ordered_rows)
    total_chunks = sum(int(r["chunks"]) for r in ordered_rows)

    print("\n========== EXTRACTION SUMMARY ==========")
    print(f"Total videos: {len(videos)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total chunks: {total_chunks}")
    print(f"JSONL: {jsonl_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
