"""Repository Indexing Worker using LangChain and pgvector"""

import os
import tempfile
import shutil
from uuid import UUID
from typing import Optional
import asyncio
from pathlib import Path

from langchain_community.document_loaders import GitLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from sqlalchemy import select, insert, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker

from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.models.project import Project
from app.models.repo import RepoFile
from app.services.github_service import parse_github_url

# Embedding model - all-MiniLM-L6-v2 produces 384-dimensional embeddings
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'

# File extensions to process
SUPPORTED_EXTENSIONS = {
    '.py', '.js', '.ts', '.jsx', '.tsx', '.java', '.cpp', '.c', 
    '.h', '.md', '.txt', '.json', '.yaml', '.yml', '.xml', '.sql',
    '.rb', '.go', '.rs', '.php', '.swift', '.kotlin', '.scala'
}

# Directories to exclude
EXCLUDED_DIRS = {
    '.git', '.github', '__pycache__', 'node_modules', '.venv', 'venv',
    'dist', 'build', '.next', '.vercel', 'coverage', '.pytest_cache',
    '.tox', '.env', '.DS_Store', '.vscode', '.idea'
}


def should_process_file(file_path: str) -> bool:
    """
    Determine if a file should be processed based on extension and path.
    
    Args:
        file_path: Path to the file
        
    Returns:
        True if file should be processed, False otherwise
    """
    # Check if any excluded directory is in the path
    parts = Path(file_path).parts
    for part in parts:
        if part in EXCLUDED_DIRS:
            return False
    
    # Check file extension
    return Path(file_path).suffix.lower() in SUPPORTED_EXTENSIONS


def filter_documents(documents: list) -> list:
    """
    Filter documents based on supported file types.
    
    Args:
        documents: List of LangChain document objects
        
    Returns:
        Filtered list of documents
    """
    filtered = []
    skipped = 0
    for doc in documents:
        file_path = doc.metadata.get('source', '')
        if should_process_file(file_path):
            filtered.append(doc)
            print(f"[INDEX_JOB]   Including: {file_path}")
        else:
            skipped += 1
    
    if skipped > 0:
        print(f"[INDEX_JOB]   Skipped {skipped} unsupported files")
    return filtered


async def clone_repository(repo_url: str, temp_dir: str) -> bool:
    """
    Clone a repository using GitLoader from LangChain.
    
    Args:
        repo_url: Repository URL (HTTPS format)
        temp_dir: Temporary directory to clone into
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # GitLoader handles the cloning internally
        print(f"Cloning repository: {repo_url}")
        loader = GitLoader(
            clone_url=repo_url,
            repo_path=temp_dir,
            branch="main"
        )
        # The loader will clone the repo when documents are loaded
        return True
    except Exception as e:
        print(f"Error cloning repository: {e}")
        return False


async def load_repository_documents(repo_url: str, temp_dir: str) -> list:
    """
    Load documents from the repository using GitLoader.
    
    Args:
        repo_url: Repository URL (HTTPS format)
        temp_dir: Temporary directory path
        
    Returns:
        List of LangChain Document objects
    """
    try:
        print(f"[INDEX_JOB] Loading documents from repository: {repo_url}")
        
        # Try main branch first, then master
        for branch in ["main", "master"]:
            try:
                print(f"[INDEX_JOB] Attempting to load from branch: {branch}")
                loader = GitLoader(
                    clone_url=repo_url,
                    repo_path=temp_dir,
                    branch=branch,
                    file_filter=lambda file_path: should_process_file(file_path)
                )
                documents = await asyncio.to_thread(loader.load)
                print(f"[INDEX_JOB] Successfully loaded {len(documents)} documents from branch '{branch}'")
                if documents:
                    return documents
            except Exception as branch_err:
                print(f"[INDEX_JOB] Failed to load from branch '{branch}': {branch_err}")
                continue
        
        print(f"[INDEX_JOB] Warning: Could not load documents from any branch")
        return []
    except Exception as e:
        print(f"[INDEX_JOB] Error loading repository documents: {e}")
        import traceback
        traceback.print_exc()
        return []


async def split_documents(documents: list) -> list:
    """
    Split documents into chunks using RecursiveCharacterTextSplitter.
    
    Args:
        documents: List of LangChain Document objects
        
    Returns:
        List of split document chunks
    """
    try:
        print(f"[INDEX_JOB]   Splitting {len(documents)} documents into chunks...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(documents)
        print(f"[INDEX_JOB]   Created {len(chunks)} chunks from {len(documents)} documents")
        return chunks
    except Exception as e:
        print(f"Error splitting documents: {e}")
        return []


async def generate_embeddings(chunks: list) -> list:
    """
    Generate embeddings for document chunks using Sentence Transformers (Hugging Face).
    
    Args:
        chunks: List of document chunks
        
    Returns:
        List of (chunk, embedding_vector) tuples
    """
    try:
        print(f"Generating embeddings for {len(chunks)} chunks...")
        # Use a Hugging Face sentence transformer model
        # all-MiniLM-L6-v2 produces 384-dimensional embeddings
        embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Generate embeddings using the model
        chunk_embeddings = []
        texts = [chunk.page_content for chunk in chunks]
        
        # Generate embeddings in batch
        embeddings_array = await asyncio.to_thread(
            embeddings_model.encode,
            texts,
            convert_to_tensor=False
        )
        
        # Combine chunks with their embeddings
        for chunk, embedding in zip(chunks, embeddings_array):
            chunk_embeddings.append((chunk, embedding.tolist()))
        
        print(f"Generated {len(chunk_embeddings)} embeddings successfully")
        return chunk_embeddings
    except Exception as e:
        print(f"Error generating embeddings: {e}")
        return []


async def store_embeddings_in_db(
    project_id: UUID,
    chunk_embeddings: list,
    db: AsyncSession
) -> int:
    """
    Store embeddings in PostgreSQL using pgvector.
    
    Aggregates multiple chunk embeddings per file by taking their mean,
    then stores one embedding per file to respect the unique constraint.
    
    Args:
        project_id: Project ID
        chunk_embeddings: List of (chunk, embedding_vector) tuples
        db: AsyncSession for database operations
        
    Returns:
        Number of files with embeddings stored
    """
    try:
        import numpy as np
        
        print(f"[INDEX_JOB] Storing {len(chunk_embeddings)} chunk embeddings in database...")
        
        # Delete existing embeddings for this project to avoid unique constraint violations
        print(f"[INDEX_JOB] Clearing old embeddings for project {project_id}...")
        await db.execute(
            text("DELETE FROM repo_files WHERE project_id = :project_id"),
            {"project_id": project_id}
        )
        await db.commit()
        print(f"[INDEX_JOB] Cleared old embeddings")
        
        # Aggregate embeddings by file path
        file_embeddings = {}
        for chunk, embedding_vector in chunk_embeddings:
            file_path = chunk.metadata.get('source', 'unknown')
            file_sha = chunk.metadata.get('commit_hash', '')
            
            if file_path not in file_embeddings:
                file_embeddings[file_path] = {
                    'embeddings': [],
                    'file_sha': file_sha
                }
            
            file_embeddings[file_path]['embeddings'].append(embedding_vector)
        
        print(f"[INDEX_JOB] Aggregating {len(file_embeddings)} unique files...")
        
        # Store one embedding per file (mean of all chunk embeddings)
        stored_count = 0
        for file_path, data in file_embeddings.items():
            try:
                # Calculate mean embedding across all chunks for this file
                embeddings_array = np.array(data['embeddings'])
                mean_embedding = np.mean(embeddings_array, axis=0).tolist()
                
                # Create a RepoFile entry with the aggregated embedding
                repo_file = RepoFile(
                    project_id=project_id,
                    file_path=file_path,
                    file_sha=data['file_sha'],
                    embedding=mean_embedding
                )
                
                db.add(repo_file)
                stored_count += 1
                
                print(f"[INDEX_JOB]   Added {file_path} ({len(data['embeddings'])} chunks)")
                
            except Exception as e:
                print(f"[INDEX_JOB] Error storing embedding for {file_path}: {e}")
                continue
        
        # Commit all entries
        if stored_count > 0:
            await db.commit()
            print(f"[INDEX_JOB] Successfully stored {stored_count} file embeddings")
        
        return stored_count
        
    except Exception as e:
        print(f"Error storing embeddings in database: {e}")
        await db.rollback()
        return 0


async def index_repo_job(project_id: UUID, repo_url: str):
    """
    Main indexing job for a repository.
    
    This function:
    1. Clones the repository locally
    2. Loads files as documents (only supported file types)
    3. Splits documents into chunks
    4. Generates embeddings using OpenAI
    5. Stores embeddings in PostgreSQL with pgvector
    
    Args:
        project_id: Project ID to index
        repo_url: Repository URL to clone and index
    """
    # Create a temporary directory for cloning
    temp_dir = tempfile.mkdtemp(prefix="autodoc_repo_")
    db_session: Optional[AsyncSession] = None
    
    try:
        print(f"[INDEX_JOB] Starting indexing job for project {project_id}")
        print(f"[INDEX_JOB] Repository URL: {repo_url}")
        
        # Get database session
        db_session = AsyncSessionLocal()
        
        # Verify project exists
        result = await db_session.execute(
            select(Project).where(Project.id == project_id)
        )
        project = result.scalar_one_or_none()
        
        if not project:
            print(f"[INDEX_JOB] ERROR: Project {project_id} not found")
            return
        
        # Step A: Load documents from repository using GitLoader
        print("[INDEX_JOB] Step A: Loading documents from repository...")
        try:
            documents = await load_repository_documents(repo_url, temp_dir)
        except Exception as e:
            print(f"[INDEX_JOB] ERROR in load_repository_documents: {e}")
            import traceback
            traceback.print_exc()
            return
        
        if not documents:
            print("[INDEX_JOB] WARNING: No documents loaded from repository")
            return
        
        # Step B: Filter documents (only supported file types)
        print("[INDEX_JOB] Step B: Filtering documents by file type...")
        filtered_docs = filter_documents(documents)
        print(f"[INDEX_JOB] Filtered to {len(filtered_docs)} supported files")
        
        if not filtered_docs:
            print("[INDEX_JOB] WARNING: No supported files found in repository")
            return
        
        # Step C: Split documents into chunks
        print("[INDEX_JOB] Step C: Splitting documents into chunks...")
        try:
            chunks = await split_documents(filtered_docs)
        except Exception as e:
            print(f"[INDEX_JOB] ERROR in split_documents: {e}")
            import traceback
            traceback.print_exc()
            return
        
        if not chunks:
            print("[INDEX_JOB] WARNING: No chunks created from documents")
            return
        
        # Step D: Generate embeddings
        print("[INDEX_JOB] Step D: Generating embeddings using Sentence Transformers...")
        try:
            chunk_embeddings = await generate_embeddings(chunks)
        except Exception as e:
            print(f"[INDEX_JOB] ERROR in generate_embeddings: {e}")
            import traceback
            traceback.print_exc()
            return
        
        if not chunk_embeddings:
            print("[INDEX_JOB] WARNING: No embeddings generated")
            return
        
        # Step E: Store in database
        print("[INDEX_JOB] Step E: Storing embeddings in PostgreSQL with pgvector...")
        try:
            stored_count = await store_embeddings_in_db(project_id, chunk_embeddings, db_session)
        except Exception as e:
            print(f"[INDEX_JOB] ERROR in store_embeddings_in_db: {e}")
            import traceback
            traceback.print_exc()
            return
        
        # Update project's latest commit SHA
        result = await db_session.execute(
            select(Project).where(Project.id == project_id)
        )
        project = result.scalar_one()
        project.latest_commit_sha = chunk_embeddings[0][0].metadata.get('commit_hash', '') if chunk_embeddings else ''
        await db_session.commit()
        
        print(f"[INDEX_JOB] SUCCESS: Indexing completed!")
        print(f"[INDEX_JOB]   - Stored {stored_count} file embeddings")
        print(f"[INDEX_JOB]   - Project {project_id} is now indexed and searchable")
        
    except Exception as e:
        print(f"[INDEX_JOB] ERROR during indexing: {e}")
        import traceback
        traceback.print_exc()
        if db_session:
            await db_session.rollback()
    
    finally:
        # Cleanup
        if db_session:
            await db_session.close()
        
        # Remove temporary directory with Windows file lock handling
        if os.path.exists(temp_dir):
            try:
                import stat
                def handle_remove_error(func, path, exc_info):
                    """Error handler for rmtree on Windows with locked files"""
                    try:
                        os.chmod(path, stat.S_IWUSR | stat.S_IRUSR | stat.S_IXUSR)
                        func(path)
                    except Exception as e:
                        print(f"[INDEX_JOB] Could not remove {path}: {e}")
                
                shutil.rmtree(temp_dir, onerror=handle_remove_error)
                print(f"[INDEX_JOB] Cleaned up temporary directory: {temp_dir}")
            except Exception as cleanup_err:
                print(f"[INDEX_JOB] Warning: Could not fully clean temp dir {temp_dir}: {cleanup_err}")
        
        print("[INDEX_JOB] Indexing job completed")

