"""GitHub API Service for AutoDoc"""

import re
import time
from typing import Optional, Tuple
import httpx
from jose import jwt as jose_jwt
from app.core.config import settings


def _get_github_jwt() -> str:
    """
    Create a JWT token for GitHub App authentication.
    
    This token is used to authenticate API calls as the GitHub App.
    
    Returns:
        JWT token string
    """
    # Get current time
    now = int(time.time())
    
    # Create the JWT payload
    payload = {
        "iat": now,
        "exp": now + 300,  # Valid for 5 minutes
        "iss": settings.GITHUB_APP_ID
    }
    
    # Encode the JWT using the private key
    try:
        token = jose_jwt.encode(payload, settings.GITHUB_APP_TOKEN, algorithm="RS256")
        return token
    except Exception as e:
        print(f"Error creating GitHub JWT: {e}")
        raise


async def _get_installation_token(installation_id: int) -> Optional[str]:
    """
    Get an installation access token for a specific installation.
    
    Args:
        installation_id: The GitHub App installation ID
        
    Returns:
        Installation access token or None on error
    """
    try:
        jwt_token = _get_github_jwt()
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"https://api.github.com/app/installations/{installation_id}/access_tokens",
                headers={
                    "Accept": "application/vnd.github.v3+json",
                    "Authorization": f"Bearer {jwt_token}"
                }
            )
            
            if response.status_code == 201:
                data = response.json()
                return data.get("token")
            else:
                print(f"Error getting installation token: {response.status_code} {response.text}")
                return None
    except Exception as e:
        print(f"Error getting installation token: {e}")
        return None



async def parse_github_url(url: str) -> Tuple[str, str]:
    """
    Parse a GitHub URL and extract owner and repository name.
    
    Supports:
    - https://github.com/owner/repo
    - https://github.com/owner/repo.git
    - git@github.com:owner/repo.git
    - owner/repo (assumed to be GitHub)
    
    Args:
        url: The GitHub repository URL
        
    Returns:
        Tuple of (owner, repo)
        
    Raises:
        ValueError: If URL format is invalid
    """
    # Handle git@github.com format
    git_ssh_pattern = r'git@github\.com:([^/]+)/([^/]+?)(?:\.git)?$'
    match = re.match(git_ssh_pattern, url)
    if match:
        return match.group(1), match.group(2)
    
    # Handle https:// format
    https_pattern = r'https://github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$'
    match = re.match(https_pattern, url)
    if match:
        return match.group(1), match.group(2)
    
    # Handle owner/repo format
    simple_pattern = r'^([^/]+)/([^/]+)$'
    match = re.match(simple_pattern, url)
    if match:
        return match.group(1), match.group(2)
    
    raise ValueError(f"Invalid GitHub URL format: {url}")


async def get_repository_info(owner: str, repo: str) -> Optional[dict]:
    """
    Get repository information from GitHub API.
    
    Args:
        owner: Repository owner username
        repo: Repository name
        
    Returns:
        Dictionary with repo info (id, default_branch, etc.) or None if not found
    """
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"https://api.github.com/repos/{owner}/{repo}",
                headers={"Accept": "application/vnd.github.v3+json"}
            )
            if response.status_code == 200:
                data = response.json()
                return {
                    "id": data.get("id"),
                    "name": data.get("name"),
                    "default_branch": data.get("default_branch"),
                    "full_name": data.get("full_name"),
                    "html_url": data.get("html_url")
                }
            return None
    except Exception as e:
        print(f"Error fetching repository info: {e}")
        return None


async def check_app_installed(owner: str, repo: str) -> Optional[int]:
    """
    Check if the GitHub App is installed on the repository.
    
    Args:
        owner: Repository owner username
        repo: Repository name
        
    Returns:
        Installation ID if app is installed, None otherwise
    """
    try:
        # Use JWT token to authenticate as the GitHub App
        jwt_token = _get_github_jwt()
        
        async with httpx.AsyncClient() as client:
            # Get the app installation for the repository
            response = await client.get(
                f"https://api.github.com/repos/{owner}/{repo}/installation",
                headers={
                    "Accept": "application/vnd.github.v3+json",
                    "Authorization": f"Bearer {jwt_token}"
                }
            )
            
            if response.status_code == 200:
                data = response.json()
                return data.get("id")
            
            # 404 means app is not installed
            return None
            
    except Exception as e:
        print(f"Error checking app installation: {e}")
        return None


async def get_install_url(owner: str, repo: str) -> str:
    """
    Generate the GitHub App installation URL for the repository.
    
    The user will be redirected to this URL to install the app.
    
    Args:
        owner: Repository owner username
        repo: Repository name
        
    Returns:
        The installation URL
    """
    app_id = settings.GITHUB_APP_ID
    return f"https://github.com/apps/{settings.GITHUB_APP_NAME}/installations/new?state={owner}/{repo}"


async def verify_repository_access(owner: str, repo: str) -> bool:
    """
    Verify that we have access to the repository.
    
    Args:
        owner: Repository owner username
        repo: Repository name
        
    Returns:
        True if repository is accessible, False otherwise
    """
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"https://api.github.com/repos/{owner}/{repo}",
                headers={"Accept": "application/vnd.github.v3+json"}
            )
            return response.status_code == 200
    except Exception as e:
        print(f"Error verifying repository access: {e}")
        return False


async def get_repo_files_list(
    owner: str, 
    repo: str, 
    branch: str = "main",
    path: str = ""
) -> list:
    """
    Get list of files in the repository.
    
    Args:
        owner: Repository owner username
        repo: Repository name
        branch: Branch name (default: main)
        path: Path within the repository (default: root)
        
    Returns:
        List of file dictionaries
    """
    try:
        async with httpx.AsyncClient() as client:
            url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}?ref={branch}"
            response = await client.get(
                url,
                headers={"Accept": "application/vnd.github.v3+json"}
            )
            
            if response.status_code == 200:
                return response.json()
            return []
            
    except Exception as e:
        print(f"Error getting repository files: {e}")
        return []
