"""Incremental Repository Update Service"""

import asyncio
from uuid import UUID
from typing import List, Dict, Set
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

from app.core.database import AsyncSessionLocal
from app.models.repo import RepoFile, DocSection
from app.models.project import Project
from app.services.writer_service import DocWriter
from app.workers.doc_generator import (
    load_repository_documents,
    filter_documents,
    split_documents,
    generate_embeddings,
    store_embeddings_in_db,
    should_process_file
)


class IncrementalUpdater:
    """Service for incrementally updating embeddings and documentation."""
    
    @staticmethod
    async def parse_github_webhook_commits(webhook_payload: dict) -> Dict[str, Set[str]]:
        """
        Parse GitHub webhook payload to extract file changes.
        
        Args:
            webhook_payload: GitHub webhook JSON payload
            
        Returns:
            Dictionary with "added", "modified", "removed" file lists
        """
        changes = {
            "added": set(),
            "modified": set(),
            "removed": set()
        }
        
        commits = webhook_payload.get("commits", [])
        
        for commit in commits:
            changes["added"].update(commit.get("added", []))
            changes["modified"].update(commit.get("modified", []))
            changes["removed"].update(commit.get("removed", []))
        
        return changes
    
    @staticmethod
    async def delete_old_embeddings(
        project_id: UUID,
        file_paths: Set[str],
        db: AsyncSession
    ) -> int:
        """
        Delete embeddings for files that were modified or removed.
        
        Args:
            project_id: The project ID
            file_paths: Set of file paths to delete
            db: AsyncSession for database operations
            
        Returns:
            Number of embeddings deleted
        """
        try:
            # Delete RepoFile entries for these files
            result = await db.execute(
                select(RepoFile).where(
                    (RepoFile.project_id == project_id) &
                    (RepoFile.file_path.in_(file_paths))
                )
            )
            files_to_delete = result.scalars().all()
            
            count = len(files_to_delete)
            
            for file in files_to_delete:
                await db.delete(file)
            
            await db.commit()
            print(f"Deleted {count} old embeddings")
            return count
            
        except Exception as e:
            print(f"Error deleting old embeddings: {e}")
            await db.rollback()
            return 0
    
    @staticmethod
    async def index_specific_files(
        project_id: UUID,
        repo_url: str,
        file_paths: Set[str],
        db: AsyncSession
    ) -> int:
        """
        Index specific files from the repository.
        
        Args:
            project_id: The project ID
            repo_url: Repository URL
            file_paths: Set of file paths to index (only these files)
            db: AsyncSession for database operations
            
        Returns:
            Number of embeddings created
        """
        try:
            import tempfile
            import shutil
            
            # Create temp directory for cloning
            temp_dir = tempfile.mkdtemp(prefix="autodoc_update_")
            
            # Load documents from repository
            documents = await load_repository_documents(repo_url, temp_dir)
            
            # Filter to only the files we care about
            filtered_docs = [
                doc for doc in documents
                if any(
                    file_path in doc.metadata.get('source', '')
                    for file_path in file_paths
                )
            ]
            
            if not filtered_docs:
                print("No documents matching the updated files")
                shutil.rmtree(temp_dir, ignore_errors=True)
                return 0
            
            # Split into chunks
            chunks = await split_documents(filtered_docs)
            
            if not chunks:
                shutil.rmtree(temp_dir, ignore_errors=True)
                return 0
            
            # Generate embeddings
            chunk_embeddings = await generate_embeddings(chunks)
            
            if not chunk_embeddings:
                shutil.rmtree(temp_dir, ignore_errors=True)
                return 0
            
            # Store in database
            stored_count = await store_embeddings_in_db(project_id, chunk_embeddings, db)
            
            # Cleanup
            shutil.rmtree(temp_dir, ignore_errors=True)
            
            return stored_count
            
        except Exception as e:
            print(f"Error indexing specific files: {e}")
            return 0
    
    @staticmethod
    async def mark_sections_dirty(
        project_id: UUID,
        file_paths: Set[str],
        db: AsyncSession
    ) -> List[str]:
        """
        Mark doc sections as dirty if they reference modified files.
        
        Args:
            project_id: The project ID
            file_paths: Set of modified/added/removed file paths
            db: AsyncSession for database operations
            
        Returns:
            List of dirty section names
        """
        try:
            # For now, mark all sections as dirty since we don't track file-to-section mappings yet
            # In a production system, you would track which files each section references
            
            result = await db.execute(
                select(DocSection).where(DocSection.project_id == project_id)
            )
            sections = result.scalars().all()
            
            dirty_sections = []
            
            for section in sections:
                section.is_dirty = True
                dirty_sections.append(section.section_name)
            
            await db.commit()
            
            print(f"Marked {len(dirty_sections)} sections as dirty")
            return dirty_sections
            
        except Exception as e:
            print(f"Error marking sections dirty: {e}")
            return []
    
    @staticmethod
    async def regenerate_dirty_sections(
        project_id: UUID,
        section_names: List[str],
        db: AsyncSession
    ) -> Dict[str, str]:
        """
        Regenerate documentation for dirty sections.
        
        Args:
            project_id: The project ID
            section_names: List of section names to regenerate
            db: AsyncSession for database operations
            
        Returns:
            Dictionary mapping section names to generated content
        """
        try:
            writer = DocWriter()
            results = {}
            
            for section_name in section_names:
                # Generate section using RAG
                # Default query - in production, you'd have custom queries per section
                query = section_name.lower()
                
                content = await writer.generate_section(
                    project_id,
                    section_name,
                    query,
                    db
                )
                
                # Update the section in database
                result = await db.execute(
                    select(DocSection).where(
                        (DocSection.project_id == project_id) &
                        (DocSection.section_name == section_name)
                    )
                )
                section = result.scalar_one_or_none()
                
                if section:
                    section.content = content
                    section.is_dirty = False
                    await db.commit()
                    results[section_name] = content
            
            return results
            
        except Exception as e:
            print(f"Error regenerating dirty sections: {e}")
            return {}
    
    @staticmethod
    async def handle_push_event(
        project_id: UUID,
        webhook_payload: dict,
        db: AsyncSession
    ) -> dict:
        """
        Handle a GitHub push event with incremental updates.
        
        Args:
            project_id: The project ID
            webhook_payload: GitHub webhook payload
            db: AsyncSession for database operations
            
        Returns:
            Status dictionary with update statistics
        """
        try:
            print(f"Processing push event for project {project_id}")
            
            # Get project info
            result = await db.execute(
                select(Project).where(Project.id == project_id)
            )
            project = result.scalar_one_or_none()
            
            if not project:
                return {"error": "Project not found"}
            
            # Parse file changes from webhook
            changes = await IncrementalUpdater.parse_github_webhook_commits(webhook_payload)
            
            status = {
                "project_id": str(project_id),
                "added_files": list(changes["added"]),
                "modified_files": list(changes["modified"]),
                "removed_files": list(changes["removed"]),
                "statistics": {}
            }
            
            # Handle removed files
            if changes["removed"]:
                print(f"Handling {len(changes['removed'])} removed files")
                deleted = await IncrementalUpdater.delete_old_embeddings(
                    project_id,
                    changes["removed"],
                    db
                )
                status["statistics"]["deleted_embeddings"] = deleted
            
            # Handle added files
            if changes["added"]:
                print(f"Re-indexing {len(changes['added'])} added files")
                added = await IncrementalUpdater.index_specific_files(
                    project_id,
                    project.github_repo_url,
                    changes["added"],
                    db
                )
                status["statistics"]["added_embeddings"] = added
            
            # Handle modified files (delete old, add new)
            if changes["modified"]:
                print(f"Re-indexing {len(changes['modified'])} modified files")
                
                # Delete old embeddings
                deleted = await IncrementalUpdater.delete_old_embeddings(
                    project_id,
                    changes["modified"],
                    db
                )
                
                # Add new embeddings
                added = await IncrementalUpdater.index_specific_files(
                    project_id,
                    project.github_repo_url,
                    changes["modified"],
                    db
                )
                
                status["statistics"]["modified_deleted"] = deleted
                status["statistics"]["modified_added"] = added
            
            # Mark affected sections as dirty
            all_changed_files = changes["added"] | changes["modified"] | changes["removed"]
            dirty_sections = await IncrementalUpdater.mark_sections_dirty(
                project_id,
                all_changed_files,
                db
            )
            
            status["dirty_sections"] = dirty_sections
            status["statistics"]["dirty_sections_count"] = len(dirty_sections)
            
            print(f"Push event processing completed: {status}")
            return status
            
        except Exception as e:
            print(f"Error handling push event: {e}")
            return {"error": str(e)}
