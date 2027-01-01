export type Repository = {
  id: string; name: string; full_name: string; owner_login: string; repo_url: string;
  github_repo_id?: number | string; private?: boolean; visibility?: 'public' | 'private' | 'unknown';
  connection_status?: string;
  description: string | null; language: string | null; stargazers_count: number;
  forks_count: number; open_issues_count: number; default_branch: string;
  indexing_status?: string; indexed_commit_id?: string | null;
};

export type IngestionResult = {
  message: string;
  repository_id: string;
  total_files_found: number;
  files_included: number;
  files_excluded: number;
  status: 'completed';
};

export type ChatCitation = {
  chunk_id: string;
  file_path: string;
  start_line: number;
  end_line: number;
  symbol_name: string | null;
  symbol_type: string | null;
  parent_symbol: string | null;
};

export type ChatResponse = {
  status: 'answered' | 'abstained';
  answer: string;
  repository_id: string;
  commit_id: string | null;
  evidence_status: 'supported' | 'partial' | 'insufficient' | 'integrity_error';
  citations: ChatCitation[];
  sources: Array<{
    chunk_id: string;
    repo_id: string;
    commit_id: string;
    file_path: string;
    language: string;
    symbol_name: string | null;
    symbol_type: string;
    parent_symbol: string | null;
    start_line: number;
    end_line: number;
  }>;
  token_count: null;
  error_reason: string | null;
};

export type ChatRequest = {
  repository_id: string;
  question: string;
  commit_id?: string;
  top_k?: number;
};

function apiBaseUrl() {
  // Browser requests stay same-origin; Next.js rewrites them to FastAPI.
  return "";
}

async function responseError(response: Response) {
  let message = `Request failed (${response.status}).`;
  try {
    const body = await response.json();
    if (typeof body.detail === "string") message = body.detail;
    else if (typeof body.message === "string") message = body.message;
  } catch { /* Keep the status message when the backend response is not JSON. */ }
  return new Error(message);
}

export async function getRepositories(): Promise<Repository[]> {
  const response = await fetch(`${apiBaseUrl()}/api/v1/repositories`, { cache: "no-store" });
  if (!response.ok) throw await responseError(response);
  return response.json() as Promise<Repository[]>;
}

export async function connectRepository(repoUrl: string): Promise<void> {
  const response = await fetch(`${apiBaseUrl()}/api/v1/repositories`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ repo_url: repoUrl }),
  });
  if (!response.ok) throw await responseError(response);
}

export async function ingestRepository(repositoryId: string): Promise<IngestionResult> {
  const response = await fetch(
    `${apiBaseUrl()}/api/v1/repositories/${encodeURIComponent(repositoryId)}/ingest`,
    { method: "POST" },
  );
  if (!response.ok) throw await responseError(response);
  return response.json() as Promise<IngestionResult>;
}

export async function askRepositoryQuestion(request: ChatRequest): Promise<ChatResponse> {
  const response = await fetch(`${apiBaseUrl()}/api/v1/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    let detail: unknown;
    try {
      detail = (await response.json()).detail;
    } catch {
      // Keep a status-based message when the backend did not return JSON.
    }
    const safeDetail = typeof detail === 'string' && /^[\w .,:;()'-]{1,200}$/.test(detail)
      ? detail.replaceAll('_', ' ')
      : `Chat request failed (${response.status}).`;
    throw new Error(safeDetail);
  }

  return response.json() as Promise<ChatResponse>;
}
