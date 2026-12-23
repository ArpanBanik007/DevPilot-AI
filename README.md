# DevPilot AI

DeveloperPilot AI is a developer workspace prototype for connecting public GitHub repositories and preparing filtered source files for future code analysis.

## Current features

- Connect public GitHub repositories and list their saved metadata.
- Pin ingestion to one GitHub commit and load its default branch file tree.
- Exclude generated directories, unsupported/binary files, oversized files, and common credential patterns.
- Parse JavaScript, TypeScript/TSX, Python, Java, C/C++, and Go with Tree-sitter; create line-addressable function/class/documentation chunks.
- Store chunk content and metadata in MongoDB and make repeated ingestion of the same commit idempotent.
- Return ingestion counts without returning source contents in the API response.

Authentication, private repositories, background jobs, embeddings, and RAG are not implemented yet. Ingestion currently runs synchronously and uses GitHub's unauthenticated API. Tree-sitter language grammars are downloaded and cached on first use; parsing falls back to line chunks if a grammar cannot load. Basic secret-pattern checks cannot identify every credential format, so repository code should still be treated as untrusted input.

## Project structure

- `frontend/` - Next.js, React, TypeScript, and Tailwind dashboard.
- `backend/` - FastAPI API, MongoDB services, and GitHub ingestion.
- `training/`, `benchmarks/`, `docs/`, `docker/` - reserved for future work.

## Backend setup

Use Python 3.14 or a compatible version, then create and activate a virtual environment in `backend/` and install dependencies:

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `MONGODB_URI` to your MongoDB Atlas connection string. Do not commit `.env`.

Start FastAPI:

```powershell
uvicorn app.main:app --reload
```

The API runs at `http://localhost:8000`. API docs are at `http://localhost:8000/docs`.

## Frontend setup

In `frontend/`, install dependencies and configure the API URL:

```powershell
cd frontend
npm install
```

Copy `.env.example` to `.env.local` (or create it) with:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

Start Next.js:

```powershell
npm run dev
```

Open `http://localhost:3000`. Use **Repositories** to connect a public GitHub URL, and **Load repository files** on a repository card to run filtered ingestion.

## Repository API

- `POST /api/v1/repositories` - connect a public GitHub repository.
- `GET /api/v1/repositories` - list connected repositories for the temporary `dev-user`.
- `POST /api/v1/repositories/{repository_id}/ingest` - fetch a commit-pinned tree, filter files, create chunks, save them in `repository_chunks`, and return ingestion counts. Completed commits return the existing job result.

Backend environment options (all optional):

- `REPOSITORY_MAX_FILE_SIZE_BYTES` defaults to `524288` (512 KiB).
- `REPOSITORY_CHUNK_MAX_LINES` defaults to `80`.
- `REPOSITORY_CHUNK_OVERLAP_LINES` defaults to `8`.
- `GITHUB_API_MIN_INTERVAL_SECONDS` defaults to `1.0`, spacing GitHub REST calls to reduce bursts. GitHub’s unauthenticated REST quota is shared by requests from the same public IP and the file loader uses one blob request per included file, so large/repeated ingestions can still exhaust the hourly quota. A rate-limited response now includes a `Retry-After` header when GitHub supplies a reset time; wait before retrying.
- `GITHUB_TOKEN` is optional and backend-only. A fine-grained or classic token with read access to public repository contents gives GitHub a higher authenticated API quota. Never put it in the frontend or commit a real token.

## Tests

From `backend/`:

```powershell
python -B -m unittest discover -s tests -v
```

After connecting a public repository, click **Load repository files** in the dashboard. The API returns the commit SHA and counts; chunk text is stored only in MongoDB. Chunk documents are in the `repository_chunks` collection and job status/statistics are in `indexing_jobs`.

From `frontend/`:

```powershell
npm run build
```
