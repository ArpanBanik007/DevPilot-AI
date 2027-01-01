# DevPilot AI

DeveloperPilot AI is a developer workspace prototype for connecting public GitHub repositories and preparing filtered source files for future code analysis.

## Current features

- Connect public GitHub repositories and list their saved metadata.
- Pin ingestion to one GitHub commit and load its default branch file tree.
- Exclude generated directories, unsupported/binary files, oversized files, and common credential patterns.
- Parse JavaScript, TypeScript/TSX, Python, Java, C/C++, and Go with Tree-sitter; create line-addressable function/class/documentation chunks.
- Store chunk content and metadata in MongoDB and make repeated ingestion of the same commit idempotent.
- Return ingestion counts without returning source contents in the API response.

Authentication, private repositories, background jobs, and RAG are not implemented yet. Ingestion currently runs synchronously and uses GitHub's unauthenticated API. Tree-sitter language grammars are downloaded and cached on first use; parsing falls back to line chunks if a grammar cannot load. Basic secret-pattern checks cannot identify every credential format, so repository code should still be treated as untrusted input. Step 7 embedding/indexing and Step 8 BM25 plus hybrid retrieval are available through the backend API; the frontend does not yet expose those actions.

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

In `frontend/`, install dependencies and configure the server-side API proxy target:

```powershell
cd frontend
npm install
```

Copy `.env.example` to `.env.local` (or create it) with:

```env
API_PROXY_TARGET=http://127.0.0.1:8000
```

The browser calls same-origin `/api/...` paths; Next.js proxies these requests to `API_PROXY_TARGET`. Do not use a `NEXT_PUBLIC_` variable for the backend target. In production, set `API_PROXY_TARGET` to a backend URL reachable from the Next.js server, preferably on a private network. Set backend `APP_WEB_ORIGINS` to the exact public frontend origin, for example `https://app.example.com` (comma-separated when more than one origin is needed). Serve the frontend over HTTPS so session cookies use `Secure`; configure the backend proxy/network so cookie headers and `Set-Cookie` responses pass through unchanged.

The session foundation defaults to a 30-minute idle timeout (`APP_SESSION_IDLE_SECONDS=1800`) and a 7-day absolute timeout (`APP_SESSION_ABSOLUTE_SECONDS=604800`). A sign-in flow is not implemented yet, and existing repository endpoints still use the temporary `dev-user` identity.

Start Next.js:

```powershell
npm run dev
```

Open `http://localhost:3000`. Use **Repositories** to connect a public GitHub URL, and **Load repository files** on a repository card to run filtered ingestion.

## Repository API

Hybrid indexing and search endpoints:

- `POST /api/v1/repositories/{repository_id}/index` - index chunks from the latest completed ingestion, or a request body with `commit_id`.
- `POST /api/v1/repositories/{repository_id}/search` - hybrid semantic + BM25 search. Request body: `{"query":"Where is user password checked?","top_k":10}`; `commit_id` is optional.

- `POST /api/v1/repositories` - connect a public GitHub repository.
- `GET /api/v1/repositories` - list connected repositories for the temporary `dev-user`.
- `POST /api/v1/repositories/{repository_id}/ingest` - fetch a commit-pinned tree, filter files, create chunks, save them in `repository_chunks`, and return ingestion counts. Completed commits return the existing job result.

Backend environment options (all optional):

- `MILVUS_URI` and `MILVUS_TOKEN` configure Zilliz Cloud. With neither value set, FastAPI still starts, while indexing and hybrid-search requests return a configuration error. Set both values for a connection; credentials are read only by the backend.
- Milvus uses the `developerpilot_code_chunks` collection with a 384-dimensional COSINE vector index; the model defaults to `sentence-transformers/all-MiniLM-L6-v2`.
- Indexing uses MongoDB chunk leases (`INDEXING_LEASE_SECONDS`) and retries failed work up to `INDEXING_MAX_RETRIES`. Expired leases can be reclaimed. Milvus entities use deterministic IDs, and MongoDB is marked indexed only after Milvus confirms the full upsert batch. Chunks previously marked indexed without a `vector_store` marker are re-indexed into Milvus automatically.
- BM25 indexes are cached per repository/commit and completed-ingestion generation. A new completed generation or detected re-index invalidates stale in-process entries; process restarts rebuild indexes from MongoDB.

- `REPOSITORY_MAX_FILE_SIZE_BYTES` defaults to `524288` (512 KiB).
- `REPOSITORY_CHUNK_MAX_LINES` defaults to `80`.
- `REPOSITORY_CHUNK_OVERLAP_LINES` defaults to `8`.
- `GITHUB_API_MIN_INTERVAL_SECONDS` defaults to `1.0`, spacing GitHub REST calls to reduce bursts. GitHub’s unauthenticated REST quota is shared by requests from the same public IP and the file loader uses one blob request per included file, so large/repeated ingestions can still exhaust the hourly quota. A rate-limited response now includes a `Retry-After` header when GitHub supplies a reset time; wait before retrying.
- `GITHUB_TOKEN` is not used by the user-triggered public repository ingestion path. That path intentionally makes unauthenticated public-only GitHub requests so a shared backend token cannot grant access to a repository whose stored visibility is stale. Do not use this global setting as user authorization.

## Tests

From `backend/`:

```powershell
python -B -m unittest discover -s tests -v
```

After connecting a public repository, click **Load repository files** in the dashboard. The API returns the commit SHA and counts; chunk text is stored only in MongoDB. Chunk documents are in the `repository_chunks` collection and job status/statistics are in `indexing_jobs`.

To create vectors, configure `MILVUS_URI` and `MILVUS_TOKEN`, then call the repository `/index` endpoint after ingestion. The first indexing request downloads the configured Sentence Transformer model if it is not cached locally. It embeds MongoDB chunks, upserts deterministic IDs into Zilliz Cloud, and then marks those chunks indexed in MongoDB. Search with the `/search` endpoint; results combine Milvus semantic search and BM25 keyword search through reciprocal rank fusion. The current BM25 cache is in-process and rebuilds from MongoDB after a new completed ingestion generation, a successful re-index, or a backend restart.

From `frontend/`:

```powershell
npm run build
```
