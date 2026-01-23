"""GitHub Webhook Endpoints for Incremental Updates"""

import hmac
import hashlib
from fastapi import APIRouter, Request, Depends, HTTPException, status, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from uuid import UUID

from app.core.config import settings
from app.core.database import get_db
from app.models.project import Project
from app.services.incremental_updater import IncrementalUpdater

router = APIRouter(prefix="/webhooks", tags=["webhooks"])


def verify_github_signature(payload_body: bytes, signature_header: str) -> bool:
    """
    Verify the GitHub webhook signature.
    
    Args:
        payload_body: The raw request body
        signature_header: The X-Hub-Signature-256 header value
        
    Returns:
        True if signature is valid, False otherwise
    """
    if not signature_header:
        return False
    
    sha_name, signature = signature_header.split("=", 1)
    
    if sha_name != "sha256":
        return False
    
    mac = hmac.new(
        settings.GITHUB_WEBHOOK_SECRET.encode(),
        msg=payload_body,
        digestmod=hashlib.sha256
    )
    
    return hmac.compare_digest(mac.hexdigest(), signature)


@router.post("/github")
async def github_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db)
):
    """
    Handle GitHub webhook events for push events.
    
    This endpoint:
    1. Verifies the webhook signature
    2. Extracts file changes from the push event
    3. Identifies affected projects
    4. Triggers background tasks for incremental indexing
    
    Args:
        request: FastAPI request object
        background_tasks: FastAPI background tasks
        db: AsyncSession for database operations
        
    Returns:
        JSON response with event processing status
    """
    # Verify signature
    signature = request.headers.get("X-Hub-Signature-256", "")
    payload_body = await request.body()
    
    if not verify_github_signature(payload_body, signature):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid webhook signature"
        )
    
    # Parse JSON
    payload = await request.json()
    event_type = request.headers.get("X-GitHub-Event", "unknown")
    
    # Only process push events
    if event_type != "push":
        return {"event": event_type, "message": "Event type not processed"}
    
    try:
        # Extract repository info
        repo_id = payload.get("repository", {}).get("id")
        
        if not repo_id:
            return {"error": "Repository ID not found in payload"}
        
        # Find project by GitHub repo ID
        result = await db.execute(
            select(Project).where(Project.github_repo_id == repo_id)
        )
        project = result.scalar_one_or_none()
        
        if not project:
            return {"message": "Project not found for this repository"}
        
        # Parse changes
        changes = await IncrementalUpdater.parse_github_webhook_commits(payload)
        
        # Don't process if no files changed
        if not any([changes["added"], changes["modified"], changes["removed"]]):
            return {"message": "No file changes detected"}
        
        print(f"Processing push to project {project.id}")
        print(f"Changed files: +{len(changes['added'])} ~{len(changes['modified'])} -{len(changes['removed'])}")
        
        # Add background task for incremental update
        background_tasks.add_task(
            IncrementalUpdater.handle_push_event,
            project.id,
            payload,
            db
        )
        
        return {
            "status": "processing",
            "project_id": str(project.id),
            "repo_name": project.repo_name,
            "files_changed": {
                "added": len(changes["added"]),
                "modified": len(changes["modified"]),
                "removed": len(changes["removed"])
            },
            "message": "Incremental indexing triggered in background"
        }
        
    except Exception as e:
        print(f"Error processing webhook: {e}")
        return {"error": str(e)}
