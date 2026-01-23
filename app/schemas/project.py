from pydantic import BaseModel, HttpUrl
from typing import Optional
from uuid import UUID
from datetime import datetime


class RepoConnectionRequest(BaseModel):
    """Schema for connecting a repository."""
    repo_url: str


class ProjectCreate(BaseModel):
    """Schema for creating a project."""
    github_repo_url: str
    repo_name: str
    main_branch: str = "main"


class ProjectResponse(BaseModel):
    """Schema for returning project data."""
    id: UUID
    owner_id: UUID
    github_repo_url: str
    github_repo_id: int
    repo_name: str
    installation_id: int
    main_branch: str
    latest_commit_sha: Optional[str]
    created_at: datetime
    updated_at: Optional[datetime]

    class Config:
        from_attributes = True


class RepoConnectionResponse(BaseModel):
    """Schema for repository connection response."""
    status: str  # "connected" or "install_required"
    project_id: Optional[UUID] = None
    install_url: Optional[str] = None
    message: Optional[str] = None
