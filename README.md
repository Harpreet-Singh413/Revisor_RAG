# Revisor RAG

Find the exact lecture video and start timestamp for any DSA concept in Striver's A2Z DSA Course.

## Project Structure

```text
Revisor_RAG/
├── backend/
│   ├── revisor.py            # FastAPI server + hybrid dense/TF-IDF + two-stage LLM timestamping
│   ├── extract_playlist.py   # YouTube playlist transcript extractor (--resume supported)
│   ├── data/
│   │   ├── manifest.csv      # Extraction status per playlist video
│   │   └── transcripts.jsonl # Chunked transcripts with segment timestamps
│   ├── Dockerfile            # CPU-only production container for FastAPI backend
│   ├── .dockerignore
│   ├── .env.example
│   ├── pyproject.toml
│   ├── uv.lock
│   └── .env                  # QDRANT_URL, QDRANT_API_KEY, GROQ_API_KEY (gitignored)
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
└── docker-compose.yml
```

## Running the Backend

```bash
cd backend
uv run uvicorn revisor:app --reload --port 8000
```

- `GET /health` — index status (`indexed_videos`, `total_chunks`, `total_playlist_videos`)
- `GET /videos` — playlist course coverage list
- `POST /ask` — returns `{ found, video_id, video_title, video_url, timestamp, seconds, description, score }`

To rebuild Qdrant vectors after updating transcripts:

```bash
cd backend
uv run python revisor.py --reingest
```

To resume extracting remaining playlist videos:

```bash
cd backend
uv run python extract_playlist.py --resume --delay 3.0
```

## Running the Frontend

```bash
python -m http.server 3000 -d frontend
```

Then open `http://localhost:3000` in your browser.

## Running with Docker

### Full Stack (Docker Compose)

```bash
docker compose up --build
```

- Backend runs at `http://localhost:8000`
- Frontend runs at `http://localhost:3000`

### Backend Only (Cloud Deployments: Render / Railway / Cloud Run / Fly.io)

Set build context to `backend/` and provide `QDRANT_URL`, `QDRANT_API_KEY`, and `GROQ_API_KEY` as runtime environment variables (the container listens on `$PORT`, defaulting to `8000`):

```bash
docker build -t revisor-backend ./backend
docker run -p 8000:8000 --env-file ./backend/.env revisor-backend
```
