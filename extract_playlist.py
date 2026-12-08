
import json
import csv
import re
import argparse
from pathlib import Path

from tqdm import tqdm
from yt_dlp import YoutubeDL
from youtube_transcript_api import YouTubeTranscriptApi


PLAYLIST_URL = (
    "https://youtube.com/playlist?"
    "list=PLgUwDviBIf0oF6QL8m22w1hIDC1vJ_BHz"
)

OUTPUT_DIR = Path("data")
CHUNK_DURATION = 120       # Target chunk duration in seconds
MAX_CHARS = 1500           # Maximum text size per chunk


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
            "video_order": len(videos) + 1
        })

    if limit:
        videos = videos[:limit]

    return info.get("title", "YouTube Playlist"), videos


def fetch_transcript(api, video_id):
    transcript = api.fetch(
        video_id,
        languages=["en"]
    )

    captions = []

    for item in transcript:
        text = item.text.strip()

        if not text:
            continue

        captions.append({
            "text": text,
            "start": float(item.start),
            "duration": float(item.duration)
        })

    return captions


def create_chunks(captions, video, playlist_name):
    chunks = []

    current = []
    chunk_start = None
    chunk_end = None

    for caption in captions:
        start = caption["start"]
        end = start + caption["duration"]

        if chunk_start is None:
            chunk_start = start

        current_text = " ".join(
            item["text"] for item in current
        )

        # Flush before adding a caption that exceeds our target.
        if current and (
            end - chunk_start > CHUNK_DURATION
            or len(current_text) + len(caption["text"]) > MAX_CHARS
        ):
            chunks.append(
                build_chunk(
                    current,
                    video,
                    playlist_name,
                    len(chunks)
                )
            )

            current = []
            chunk_start = start

        current.append(caption)
        chunk_end = end

    # Save the remaining captions.
    if current:
        chunks.append(
            build_chunk(
                current,
                video,
                playlist_name,
                len(chunks)
            )
        )

    return chunks


def build_chunk(captions, video, playlist_name, index):
    start = captions[0]["start"]

    last = captions[-1]
    end = last["start"] + last["duration"]

    text = " ".join(
        caption["text"] for caption in captions
    )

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
            "youtube_url": (
                f'{video["url"]}&t={int(start)}s'
            ),

            "chunk_index": index,

            "start_time": round(start, 2),
            "end_time": round(end, 2),

            "start_timestamp": format_timestamp(start),
            "end_timestamp": format_timestamp(end),

            "language": "en",
            "source": "youtube_transcript"
        }
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of videos for testing."
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)

    playlist_name, videos = get_playlist_videos(
        PLAYLIST_URL,
        args.limit
    )

    print(f"\nPlaylist: {playlist_name}")
    print(f"Videos found: {len(videos)}")

    if not videos:
        print("No videos found.")
        return

    api = YouTubeTranscriptApi()

    jsonl_path = OUTPUT_DIR / "transcripts.jsonl"
    manifest_path = OUTPUT_DIR / "manifest.csv"

    total_chunks = 0
    successful = 0
    failed = 0

    with open(
        jsonl_path, "w", encoding="utf-8"
    ) as jsonl_file, open(
        manifest_path, "w", newline="", encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "video_order",
                "video_id",
                "title",
                "url",
                "status",
                "chunks",
                "error"
            ]
        )

        writer.writeheader()

        for video in tqdm(videos, desc="Extracting videos"):

            try:
                captions = fetch_transcript(
                    api, video["video_id"]
                )

                if not captions:
                    raise ValueError("Empty transcript")

                chunks = create_chunks(
                    captions,
                    video,
                    playlist_name
                )

                for chunk in chunks:
                    jsonl_file.write(
                        json.dumps(
                            chunk,
                            ensure_ascii=False
                        ) + "\n"
                    )

                jsonl_file.flush()

                total_chunks += len(chunks)
                successful += 1

                writer.writerow({
                    **video,
                    "status": "success",
                    "chunks": len(chunks),
                    "error": ""
                })

                print(
                    f'\n[OK] {video["title"]}: '
                    f'{len(chunks)} chunks'
                )

            except Exception as error:
                failed += 1

                writer.writerow({
                    **video,
                    "status": "failed",
                    "chunks": 0,
                    "error": str(error)[:300]
                })

                print(
                    f'\n[FAILED] {video["title"]}: {error}'
                )

            csv_file.flush()

    print("\n========== EXTRACTION SUMMARY ==========")
    print(f"Total videos: {len(videos)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total chunks: {total_chunks}")
    print(f"JSONL: {jsonl_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
