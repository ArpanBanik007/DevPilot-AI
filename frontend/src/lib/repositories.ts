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

function apiBaseUrl() {
  const baseUrl = process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "");
  if (!baseUrl) throw new Error("NEXT_PUBLIC_API_URL is not configured.");
  return baseUrl;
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
