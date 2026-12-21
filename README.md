# DevPilot AI

DeveloperPilot AI is a developer workspace prototype for connecting public GitHub repositories and preparing filtered source files for future code analysis.

## Current features

- Connect public GitHub repositories and list their saved metadata.
- Load a repository's default branch file tree and filter source and documentation files.
- Exclude generated directories, unsupported/binary files, oversized files, and common credential patterns.
- Return ingestion counts without storing repository source contents.

Authentication, private repositories, background ingestion, embeddings, and RAG are not implemented yet. Ingestion currently runs synchronously and uses GitHub's unauthenticated API.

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
- `POST /api/v1/repositories/{repository_id}/ingest` - fetch and filter repository files, returning ingestion counts.

The file size limit defaults to 512 KiB and can be changed with `REPOSITORY_MAX_FILE_SIZE_BYTES` in the backend environment.

## Tests

From `backend/`:

```powershell
python -B -m unittest discover -s tests -v
```

From `frontend/`:

```powershell
npm run build
```
