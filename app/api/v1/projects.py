"""Projects API endpoints"""

from fastapi import APIRouter, Depends, HTTPException, status, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from uuid import UUID
from app.core.database import get_db
from app.api.deps import get_current_user
from app.models.user import User
from app.models.project import Project
from app.schemas.project import (
    RepoConnectionRequest,
    ProjectResponse,
    RepoConnectionResponse
)
from app.services.github_service import (
    parse_github_url,
    check_app_installed,
    get_install_url,
    get_repository_info
)
from app.workers.doc_generator import index_repo_job

router = APIRouter(prefix="/projects", tags=["projects"])


@router.post("/connect", response_model=RepoConnectionResponse)
async def connect_repository(
    connection_request: RepoConnectionRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
) -> dict:
    """
    Connect a GitHub repository to AutoDoc.
    
    This endpoint:
    1. Parses the GitHub URL
    2. Checks if the GitHub App is installed
    3. If installed: Creates a Project entry and triggers indexing
    4. If not installed: Returns the installation URL for the user to install the app
    
    Args:
        connection_request: Repository connection details
        background_tasks: FastAPI background tasks for async indexing
        current_user: Current authenticated user
        db: AsyncSession for database operations
        
    Returns:
        Response with status and either project_id (if connected) or install_url
        
    Raises:
        HTTPException: If repository URL is invalid or inaccessible
    """
    repo_url = connection_request.repo_url.strip()
    
    # Parse the GitHub URL
    try:
        owner, repo = await parse_github_url(repo_url)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid GitHub URL: {str(e)}"
        )
    
    # Get repository information
    repo_info = await get_repository_info(owner, repo)
    if not repo_info:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Repository not found or is not accessible"
        )
    
    # Check if app is already installed
    installation_id = await check_app_installed(owner, repo)
    
    if installation_id is None:
        # App is not installed, return the installation URL
        install_url = await get_install_url(owner, repo)
        return {
            "status": "install_required",
            "install_url": install_url,
            "message": f"Please install the AutoDoc GitHub App to connect this repository."
        }
    
    # Check if project already exists
    result = await db.execute(
        select(Project).where(
            Project.github_repo_id == repo_info["id"],
            Project.owner_id == current_user.id
        )
    )
    existing_project = result.scalar_one_or_none()
    
    if existing_project:
        return {
            "status": "connected",
            "project_id": existing_project.id,
            "message": "Repository already connected"
        }
    
    # Create new project
    new_project = Project(
        owner_id=current_user.id,
        github_repo_url=repo_info["html_url"],
        github_repo_id=repo_info["id"],
        repo_name=repo_info["name"],
        installation_id=installation_id,
        main_branch=repo_info["default_branch"]
    )
    
    db.add(new_project)
    await db.commit()
    await db.refresh(new_project)
    
    # Trigger background indexing task
    background_tasks.add_task(
        index_repo_job,
        project_id=new_project.id,
        repo_url=repo_info["html_url"]
    )
    
    return {
        "status": "connected",
        "project_id": new_project.id,
        "message": "Repository connected successfully. Indexing started in the background."
    }


@router.post("/{project_id}/index")
async def trigger_indexing(
    project_id: UUID,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
) -> dict:
    """
    Manually trigger repository indexing.
    
    Use this if the automatic background indexing didn't complete.
    """
    # Verify project ownership
    result = await db.execute(
        select(Project).where(
            (Project.id == project_id) &
            (Project.owner_id == current_user.id)
        )
    )
    project = result.scalar_one_or_none()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found or access denied"
        )
    
    # Trigger background indexing task
    background_tasks.add_task(
        index_repo_job,
        project_id=project.id,
        repo_url=project.github_repo_url
    )
    
    return {
        "status": "indexing_started",
        "project_id": str(project_id),
        "message": "Indexing triggered. Check /projects/{project_id}/indexing-status for progress."
    }


@router.get("/{project_id}/indexing-status")
async def get_indexing_status(
    project_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
) -> dict:
    """
    Check the indexing status of a project.
    
    Args:
        project_id: The project ID
        current_user: Current authenticated user
        db: AsyncSession for database operations
        
    Returns:
        Status with indexed file count
    """
    # Verify project ownership
    result = await db.execute(
        select(Project).where(
            (Project.id == project_id) &
            (Project.owner_id == current_user.id)
        )
    )
    project = result.scalar_one_or_none()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found or access denied"
        )
    
    # Count indexed files
    from app.models.repo import RepoFile
    result = await db.execute(
        select(RepoFile).where(RepoFile.project_id == project_id)
    )
    repo_files = result.scalars().all()
    
    return {
        "project_id": str(project_id),
        "indexed_file_count": len(repo_files),
        "status": "indexing_complete" if repo_files else "indexing_in_progress",
        "message": f"Found {len(repo_files)} indexed files" if repo_files else "Indexing in progress or no files indexed yet"
    }


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(
    project_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
) -> Project:
    """
    Get a specific project (user must be the owner).
    
    Args:
        project_id: The project ID
        current_user: Current authenticated user
        db: AsyncSession for database operations
        
    Returns:
        Project details
        
    Raises:
        HTTPException: If project not found or user doesn't have access
    """
    result = await db.execute(
        select(Project).where(
            Project.id == project_id,
            Project.owner_id == current_user.id
        )
    )
    project = result.scalar_one_or_none()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found or you don't have access"
        )
    
    return project


@router.get("/", response_model=list[ProjectResponse])
async def list_projects(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
) -> list:
    """
    List all projects owned by the current user.
    
    Args:
        current_user: Current authenticated user
        db: AsyncSession for database operations
        
    Returns:
        List of projects
    """
    result = await db.execute(
        select(Project).where(Project.owner_id == current_user.id)
    )
    projects = result.scalars().all()
    return projects


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(
    project_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Delete a project and all associated data (user must be the owner).
    
    Args:
        project_id: The project ID
        current_user: Current authenticated user
        db: AsyncSession for database operations
        
    Raises:
        HTTPException: If project not found or user doesn't have access
    """
    result = await db.execute(
        select(Project).where(
            Project.id == project_id,
            Project.owner_id == current_user.id
        )
    )
    project = result.scalar_one_or_none()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found or you don't have access"
        )
    
    await db.delete(project)
    await db.commit()
