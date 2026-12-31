
import httpx


class GitHubRepositoryError(Exception):
    """Safe, public-facing classification of GitHub repository lookup failures."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code


async def fetch_github_repository(owner: str, repo: str):

    url = f"https://api.github.com/repos/{owner}/{repo}"

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"
    }

    async with httpx.AsyncClient(timeout=15.0) as client:

        response = await client.get(
            url,
            headers=headers
        )

    if response.status_code == 401:
        raise GitHubRepositoryError(401, "GitHub authentication failed or access was denied")
    if response.status_code == 403:
        rate_limited = (
            response.headers.get("X-RateLimit-Remaining") == "0"
            or response.headers.get("Retry-After") is not None
        )
        if not rate_limited and response.content:
            try:
                body = response.json()
                message = body.get("message", "") if isinstance(body, dict) else ""
                rate_limited = isinstance(message, str) and "rate limit" in message.lower()
            except (ValueError, TypeError):
                pass
        if rate_limited:
            raise GitHubRepositoryError(429, "GitHub API rate limit reached; try again later")
        raise GitHubRepositoryError(403, "GitHub denied access to this repository")
    if response.status_code == 404:
        raise GitHubRepositoryError(404, "GitHub repository was not found or is inaccessible")
    if response.status_code == 429:
        raise GitHubRepositoryError(429, "GitHub API rate limit reached; try again later")
    if response.is_error:
        raise GitHubRepositoryError(502, "GitHub API is temporarily unavailable")

    try:
        payload = response.json()
    except (ValueError, TypeError) as error:
        raise GitHubRepositoryError(502, "GitHub returned an invalid repository response") from error
    if not isinstance(payload, dict):
        raise GitHubRepositoryError(502, "GitHub returned an invalid repository response")
    return payload
