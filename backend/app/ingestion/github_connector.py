
import httpx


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

    if response.status_code == 404:
        raise ValueError("GitHub repository not found or not public")

    if response.status_code == 403:
        raise ValueError("GitHub API rate limit exceeded or access denied")

    response.raise_for_status()

    return response.json()
