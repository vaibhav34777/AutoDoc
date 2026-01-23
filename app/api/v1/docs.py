"""Documentation Retrieval and Generation API Endpoints"""

from fastapi import APIRouter, Depends, HTTPException, status, BackgroundTasks, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from uuid import UUID
from typing import Optional, List

from app.core.database import get_db
from app.api.deps import get_current_user
from app.models.user import User
from app.models.project import Project
from app.models.repo import DocSection, DocVersion
from app.services.writer_service import DocWriter
from app.services.version_service import VersionService

router = APIRouter(prefix="/docs", tags=["docs"])


@router.get("/projects/{project_id}/docs/latest")
async def get_latest_docs(
    project_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Get the latest documentation version for a project.
    
    Args:
        project_id: The project ID
        current_user: Current authenticated user
        db: AsyncSession for database operations
        
    Returns:
        JSON structure with all documentation sections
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
    
    # Get latest version
    latest_version = await VersionService.get_latest_version(project_id, db)
    
    if not latest_version or not latest_version.content_json:
        # If no version exists, compile current sections
        result = await db.execute(
            select(DocSection).where(DocSection.project_id == project_id)
        )
        sections = result.scalars().all()
        
        if not sections:
            return {
                "project_id": str(project_id),
                "message": "No documentation generated yet",
                "sections": {}
            }
        
        sections_data = {
            section.section_name: {
                "content": section.content or "",
                "is_dirty": section.is_dirty,
                "last_generated": section.last_generated.isoformat() if section.last_generated else None
            }
            for section in sections
        }
        
        return {
            "project_id": str(project_id),
            "version": "draft",
            "sections": sections_data
        }
    
    return {
        "project_id": str(project_id),
        "version": latest_version.version_num,
        "commit_sha": latest_version.commit_sha,
        "created_at": latest_version.created_at.isoformat(),
        "content": latest_version.content_json
    }


@router.get("/projects/{project_id}/docs/diff")
async def get_docs_diff(
    project_id: UUID,
    v1: int = Query(..., description="Version number 1"),
    v2: int = Query(..., description="Version number 2"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Get a diff between two documentation versions.
    
    Args:
        project_id: The project ID
        v1: First version number
        v2: Second version number
        current_user: Current authenticated user
        db: AsyncSession for database operations
        
    Returns:
        Diff text showing changes between versions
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
    
    # Get both versions
    version1 = await VersionService.get_version_by_number(project_id, v1, db)
    version2 = await VersionService.get_version_by_number(project_id, v2, db)
    
    if not version1 or not version2:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="One or both versions not found"
        )
    
    # Generate diff
    diff_text = await VersionService.get_version_diff(version1, version2)
    
    return {
        "project_id": str(project_id),
        "version_1": v1,
        "version_2": v2,
        "diff": diff_text
    }


@router.get("/projects/{project_id}/sections")
async def list_doc_sections(
    project_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    List all documentation sections for a project.
    
    Args:
        project_id: The project ID
        current_user: Current authenticated user
        db: AsyncSession for database operations
        
    Returns:
        List of sections with their metadata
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
    
    # Get all sections
    result = await db.execute(
        select(DocSection).where(DocSection.project_id == project_id)
    )
    sections = result.scalars().all()
    
    return {
        "project_id": str(project_id),
        "sections": [
            {
                "id": str(section.id),
                "name": section.section_name,
                "is_dirty": section.is_dirty,
                "last_generated": section.last_generated.isoformat() if section.last_generated else None,
                "content_length": len(section.content or "")
            }
            for section in sections
        ]
    }


@router.post("/projects/{project_id}/generate")
async def generate_project_docs(
    project_id: UUID,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Generate documentation for the entire project based on indexed code files.
    
    This endpoint:
    1. Retrieves indexed code files (RepoFile entries with embeddings)
    2. Uses LLM to generate documentation sections from the code
    3. Stores generated sections in DocSection table
    4. Creates a version snapshot of the generated docs
    
    Args:
        project_id: The project ID
        background_tasks: FastAPI background tasks for async generation
        current_user: Current authenticated user
        db: AsyncSession for database operations
        
    Returns:
        Status message indicating generation has started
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
    
    # Check if repo files have been indexed
    from app.models.repo import RepoFile
    result = await db.execute(
        select(RepoFile).where(RepoFile.project_id == project_id).limit(1)
    )
    if not result.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No indexed files found. Please wait for the indexing job to complete or check if the repository was properly connected."
        )
    
    # Add background task to generate docs
    async def generate_docs_task():
        """Background task to generate documentation"""
        # Create a fresh database session for the background task
        from app.core.database import AsyncSessionLocal
        bg_db = AsyncSessionLocal()
        
        try:
            print(f"[DOCS_GEN] Starting documentation generation for project {project_id}")
            
            # Get all indexed files for this project
            result = await bg_db.execute(
                select(RepoFile).where(RepoFile.project_id == project_id)
            )
            repo_files = result.scalars().all()
            
            if not repo_files:
                print(f"[DOCS_GEN] No indexed files found for project {project_id}")
                return
            
            print(f"[DOCS_GEN] Found {len(repo_files)} indexed files")
            
            # Generate documentation using DocWriter
            writer = DocWriter()
            
            # Generate common documentation sections
            sections_to_generate = [
                ("Overview", "Provide a comprehensive overview of the project"),
                ("Installation", "Installation and setup instructions"),
                ("Usage", "How to use the project"),
                ("API Reference", "API endpoints and functions"),
                ("Configuration", "Configuration options"),
                ("Contributing", "Contribution guidelines"),
            ]
            
            generated_sections = {}
            
            for section_name, section_prompt in sections_to_generate:
                try:
                    print(f"[DOCS_GEN] Generating section: {section_name}")
                    
                    # Create context from indexed files
                    file_context = "\n\n".join([
                        f"File: {rf.file_path}\nContent: {rf.file_sha}"
                        for rf in repo_files[:5]  # Use first 5 files as context
                    ])
                    
                    # Generate content using writer service
                    content = await writer.generate_section(
                        project_id,
                        section_name,
                        section_prompt,
                        bg_db
                    )
                    
                    if content:
                        generated_sections[section_name] = content
                        print(f"[DOCS_GEN] Generated section: {section_name}")
                    
                except Exception as e:
                    print(f"[DOCS_GEN] Error generating section {section_name}: {e}")
                    continue
            
            if generated_sections:
                print(f"[DOCS_GEN] Successfully generated {len(generated_sections)} sections")
                
                # Save generated sections to database
                from datetime import datetime
                saved_count = 0
                for section_name, content in generated_sections.items():
                    try:
                        # Check if section already exists
                        result = await bg_db.execute(
                            select(DocSection).where(
                                (DocSection.project_id == project_id) &
                                (DocSection.section_name == section_name)
                            )
                        )
                        existing_section = result.scalar_one_or_none()
                        
                        if existing_section:
                            # Update existing section
                            existing_section.content = content
                            existing_section.is_dirty = False
                            existing_section.last_generated = datetime.utcnow()
                        else:
                            # Create new section
                            new_section = DocSection(
                                project_id=project_id,
                                section_name=section_name,
                                content=content,
                                is_dirty=False,
                                last_generated=datetime.utcnow()
                            )
                            bg_db.add(new_section)
                        
                        await bg_db.commit()
                        saved_count += 1
                        print(f"[DOCS_GEN] Saved section: {section_name}")
                    except Exception as section_err:
                        await bg_db.rollback()
                        print(f"[DOCS_GEN] Error saving section {section_name}: {section_err}")
                        continue
                
                print(f"[DOCS_GEN] Successfully saved {saved_count}/{len(generated_sections)} sections to database")
                print(f"[DOCS_GEN] Documentation generation complete!")
            else:
                print(f"[DOCS_GEN] No sections were generated")
                
        except Exception as e:
            print(f"[DOCS_GEN] Error during documentation generation: {e}")
            await bg_db.rollback()
            import traceback
            traceback.print_exc()
        finally:
            # Close the background session
            await bg_db.close()
    
    background_tasks.add_task(generate_docs_task)
    
    return {
        "status": "generating",
        "message": "Documentation generation started in the background",
        "project_id": str(project_id)
    }


@router.post("/projects/{project_id}/sections/{section_name}/regenerate")
async def regenerate_section(
    project_id: UUID,
    section_name: str,
    query: Optional[str] = None,
    background_tasks: BackgroundTasks = None,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Regenerate a specific documentation section.
    
    Args:
        project_id: The project ID
        section_name: Name of the section to regenerate
        query: Custom query for RAG retrieval (optional)
        background_tasks: FastAPI background tasks
        current_user: Current authenticated user
        db: AsyncSession for database operations
        
    Returns:
        Status response with generation task ID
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
    
    # Verify section exists
    result = await db.execute(
        select(DocSection).where(
            (DocSection.project_id == project_id) &
            (DocSection.section_name == section_name)
        )
    )
    section = result.scalar_one_or_none()
    
    if not section:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Section not found"
        )
    
    # Use provided query or default to section name
    search_query = query or section_name.lower()
    
    # Add background task to regenerate
    async def regenerate_task():
        writer = DocWriter()
        content = await writer.generate_section(
            project_id,
            section_name,
            search_query,
            db
        )
        
        # Update section
        section.content = content
        section.is_dirty = False
        await db.commit()
    
    background_tasks.add_task(regenerate_task)
    
    return {
        "status": "regeneration_started",
        "project_id": str(project_id),
        "section": section_name,
        "message": "Section regeneration triggered in background"
    }


@router.post("/projects/{project_id}/versions/snapshot")
async def create_version_snapshot(
    project_id: UUID,
    commit_sha: str,
    background_tasks: BackgroundTasks = None,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Create a snapshot of the current documentation as a new version.
    
    Args:
        project_id: The project ID
        commit_sha: The commit SHA this version corresponds to
        background_tasks: FastAPI background tasks
        current_user: Current authenticated user
        db: AsyncSession for database operations
        
    Returns:
        The created version details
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
    
    # Create snapshot
    version = await VersionService.create_version_snapshot(
        project_id,
        commit_sha,
        db
    )
    
    if not version:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create version snapshot"
        )
    
    return {
        "status": "success",
        "version": {
            "id": str(version.id),
            "version_num": version.version_num,
            "commit_sha": version.commit_sha,
            "created_at": version.created_at.isoformat(),
            "markdown_url": version.markdown_url,
            "pdf_url": version.pdf_url
        }
    }


@router.get("/projects/{project_id}/versions")
async def list_versions(
    project_id: UUID,
    limit: int = Query(10, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    List all documentation versions for a project.
    
    Args:
        project_id: The project ID
        limit: Maximum number of versions to return
        current_user: Current authenticated user
        db: AsyncSession for database operations
        
    Returns:
        List of documentation versions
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
    
    # Get versions
    result = await db.execute(
        select(DocVersion)
        .where(DocVersion.project_id == project_id)
        .order_by(DocVersion.created_at.desc())
        .limit(limit)
    )
    versions = result.scalars().all()
    
    return {
        "project_id": str(project_id),
        "versions": [
            {
                "id": str(v.id),
                "version_num": v.version_num,
                "commit_sha": v.commit_sha,
                "created_at": v.created_at.isoformat(),
                "markdown_url": v.markdown_url,
                "pdf_url": v.pdf_url
            }
            for v in versions
        ]
    }
