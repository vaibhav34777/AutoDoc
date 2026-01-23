#!/usr/bin/env python3
"""
Standalone script to clone a repo, index it, generate docs, and print them.
No database, no ORM models - everything in-memory.
"""

import asyncio
import os
import tempfile
import shutil
from uuid import uuid4
import sys
import json

# Add the app to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langchain_community.document_loaders import GitLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
import numpy as np

from app.core.config import settings


# Configuration
REPO_URL = "https://github.com/vaibhav34777/BioMedGPT"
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
    """Check if a file should be processed."""
    from pathlib import Path
    
    # Check if any excluded directory is in the path
    parts = Path(file_path).parts
    if any(part in EXCLUDED_DIRS for part in parts):
        return False
    
    # Check extension
    if file_path.endswith(tuple(SUPPORTED_EXTENSIONS)):
        return True
    
    return False


async def load_repository_documents(repo_url: str, temp_dir: str) -> list:
    """Load documents from the repository using GitLoader."""
    try:
        print(f"\n[INDEXING] Loading documents from repository: {repo_url}")
        
        # Try main branch first, then master
        for branch in ["main", "master"]:
            try:
                print(f"[INDEXING] Attempting to load from branch: {branch}")
                loader = GitLoader(
                    clone_url=repo_url,
                    repo_path=temp_dir,
                    branch=branch,
                    file_filter=lambda file_path: should_process_file(file_path)
                )
                documents = await asyncio.to_thread(loader.load)
                print(f"[INDEXING] Successfully loaded {len(documents)} documents from branch '{branch}'")
                if documents:
                    return documents
            except Exception as branch_err:
                print(f"[INDEXING] Failed to load from branch '{branch}': {branch_err}")
                continue
        
        print(f"[INDEXING] Warning: Could not load documents from any branch")
        return []
    except Exception as e:
        print(f"[INDEXING] Error loading repository documents: {e}")
        return []


def filter_documents(documents: list) -> list:
    """Filter documents based on supported file types."""
    filtered = []
    skipped = 0
    for doc in documents:
        file_path = doc.metadata.get('source', '')
        if should_process_file(file_path):
            filtered.append(doc)
            print(f"[INDEXING]   Including: {file_path}")
        else:
            skipped += 1
    
    if skipped > 0:
        print(f"[INDEXING]   Skipped {skipped} unsupported files")
    return filtered


async def split_documents(documents: list) -> list:
    """Split documents into chunks using RecursiveCharacterTextSplitter."""
    try:
        print(f"[INDEXING]   Splitting {len(documents)} documents into chunks...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(documents)
        print(f"[INDEXING]   Created {len(chunks)} chunks from {len(documents)} documents")
        return chunks
    except Exception as e:
        print(f"[INDEXING] Error splitting documents: {e}")
        return []


async def generate_embeddings(chunks: list) -> list:
    """Generate embeddings for document chunks."""
    try:
        print(f"[INDEXING]   Generating embeddings for {len(chunks)} chunks...")
        
        # Load model once
        print(f"[INDEXING]   Loading model: {EMBEDDING_MODEL}")
        embeddings_model = SentenceTransformer(EMBEDDING_MODEL)
        
        # Generate embeddings in batch
        texts = [chunk.page_content for chunk in chunks]
        embeddings_array = await asyncio.to_thread(
            embeddings_model.encode,
            texts,
            convert_to_tensor=False
        )
        
        # Combine chunks with their embeddings
        chunk_embeddings = []
        for chunk, embedding in zip(chunks, embeddings_array):
            chunk_embeddings.append((chunk, embedding.tolist()))
        
        print(f"[INDEXING]   Generated {len(chunk_embeddings)} embeddings successfully")
        return chunk_embeddings
    except Exception as e:
        print(f"[INDEXING] Error generating embeddings: {e}")
        return []


def create_in_memory_index(chunk_embeddings: list) -> dict:
    """Create an in-memory index from chunk embeddings."""
    print(f"[INDEXING]   Creating in-memory index...")
    
    # Aggregate by file path
    file_index = {}
    for chunk, embedding in chunk_embeddings:
        file_path = chunk.metadata.get('source', 'unknown')
        
        if file_path not in file_index:
            file_index[file_path] = {
                'embeddings': [],
                'chunks': [],
                'content': []
            }
        
        file_index[file_path]['embeddings'].append(embedding)
        file_index[file_path]['chunks'].append(chunk)
        file_index[file_path]['content'].append(chunk.page_content)
    
    print(f"[INDEXING]   Indexed {len(file_index)} unique files")
    return file_index


async def retrieve_code_snippets(
    query: str,
    file_index: dict,
    top_k: int = 5
) -> list:
    """Retrieve relevant code snippets based on query embedding similarity."""
    try:
        # Generate query embedding
        embeddings_model = SentenceTransformer(EMBEDDING_MODEL)
        query_embedding = await asyncio.to_thread(
            embeddings_model.encode,
            query,
            convert_to_tensor=False
        )
        query_embedding = np.array(query_embedding)
        
        # Calculate similarity for all file embeddings
        similarities = []
        for file_path, data in file_index.items():
            # Mean embedding for the file
            file_embeddings = np.array(data['embeddings'])
            file_embedding = np.mean(file_embeddings, axis=0)
            
            # Cosine similarity
            similarity = np.dot(query_embedding, file_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(file_embedding) + 1e-10
            )
            similarities.append((file_path, similarity))
        
        # Sort by similarity and return top K
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        snippets = []
        for file_path, similarity in similarities[:top_k]:
            snippets.append({
                "file_path": file_path,
                "relevance_score": float(similarity),
                "content_preview": file_index[file_path]['content'][0][:200] + "..."
            })
        
        return snippets
    except Exception as e:
        print(f"Error retrieving snippets: {e}")
        return []


async def generate_section(
    section_name: str,
    query: str,
    file_index: dict,
    llm
) -> str:
    """Generate a documentation section."""
    try:
        print(f"  Retrieving relevant code for: {section_name}")
        
        # Retrieve relevant snippets
        snippets = await retrieve_code_snippets(query, file_index, top_k=5)
        
        if not snippets:
            return f"# {section_name}\n\nNo relevant code snippets found for this section."
        
        # Format snippets for the prompt
        snippets_text = "## Relevant Code Snippets\n\n"
        for snippet in snippets:
            snippets_text += f"**File:** `{snippet['file_path']}`\n"
            snippets_text += f"**Relevance:** {snippet['relevance_score']:.2%}\n\n"
        
        # Create the prompt
        prompt_template = ChatPromptTemplate.from_template("""
You are a technical writer specializing in software documentation.

Based ONLY on the provided code snippets and file information, write a detailed Markdown section titled "{section_name}".

{snippets_text}

Instructions:
1. Write in clear, concise technical language
2. Include code examples from the snippets where relevant
3. Cite the specific files used (e.g., "in `src/main.py`")
4. Format as proper Markdown with headers, lists, and code blocks
5. Focus on explaining what the code does and how to use it
6. Do NOT add information not present in the code snippets

Generate the documentation section now:
        """)
        
        # Generate
        print(f"  Generating with Gemini...")
        chain = prompt_template | llm
        
        result = await asyncio.to_thread(
            chain.invoke,
            {
                "section_name": section_name,
                "snippets_text": snippets_text
            }
        )
        
        return result.content
        
    except Exception as e:
        print(f"Error generating section: {e}")
        return f"# {section_name}\n\nError: {str(e)}"


def analyze_repository_structure(file_index: dict) -> dict:
    """Analyze repo structure from file index."""
    file_types = {}
    directories = set()
    
    for file_path in file_index.keys():
        # Extract extension
        if '.' in file_path:
            ext = file_path.split('.')[-1]
            file_types[ext] = file_types.get(ext, 0) + 1
        
        # Extract directory
        if '/' in file_path or '\\' in file_path:
            sep = '/' if '/' in file_path else '\\'
            dir_path = sep.join(file_path.split(sep)[:-1])
            directories.add(dir_path)
    
    # Detect technologies
    techs = []
    if 'py' in file_types:
        techs.append('Python')
    if any(ext in file_types for ext in ['js', 'ts', 'jsx', 'tsx']):
        techs.append('JavaScript/TypeScript')
    if 'java' in file_types:
        techs.append('Java')
    if any(ext in file_types for ext in ['cpp', 'c', 'h']):
        techs.append('C/C++')
    if any(ext in file_types for ext in ['go']):
        techs.append('Go')
    
    return {
        "total_files": len(file_index),
        "file_types": file_types,
        "technologies": techs,
        "has_tests": any('test' in f.lower() for f in file_index.keys()),
        "has_config": any(f.lower().endswith(('.yml', '.yaml', '.json', '.toml', '.ini')) for f in file_index.keys()),
        "has_readme": any('readme' in f.lower() for f in file_index.keys()),
    }


def generate_dynamic_sections(repo_analysis: dict) -> list:
    """Generate section configs based on repo."""
    sections = []
    
    sections.append({
        "name": "Project Overview",
        "query": "project structure purpose main functionality what does this project do",
    })
    
    if 'Python' in repo_analysis.get("technologies", []):
        sections.append({
            "name": "Python Modules & Architecture",
            "query": "Python modules classes functions architecture how is code organized",
        })
    
    if 'JavaScript/TypeScript' in repo_analysis.get("technologies", []):
        sections.append({
            "name": "Frontend/Node.js Structure",
            "query": "JavaScript TypeScript React Vue components modules how to use",
        })
    
    if repo_analysis.get("has_tests"):
        sections.append({
            "name": "Testing & Quality",
            "query": "tests testing test files how to run tests test coverage",
        })
    
    if repo_analysis.get("has_config"):
        sections.append({
            "name": "Setup & Configuration",
            "query": "configuration setup install dependencies requirements how to setup environment",
        })
    
    if repo_analysis.get("has_readme"):
        sections.append({
            "name": "Core Functionality Guide",
            "query": "main features functionality usage examples how to use this project",
        })
    
    sections.append({
        "name": "Development & Contributing",
        "query": "development workflow how to contribute code style conventions pull requests",
    })
    
    return sections


async def main():
    """Main function to clone, index, and generate docs."""
    
    print("\n" + "="*80)
    print("AutoDoc Standalone - Clone, Index, and Generate Documentation (IN-MEMORY)")
    print("="*80)
    
    # Create a temporary directory for the clone
    temp_dir = tempfile.mkdtemp(prefix="autodoc_repo_")
    print(f"\n[SETUP] Using temporary directory: {temp_dir}")
    
    try:
        # Initialize LLM
        print("\n[SETUP] Initializing Gemini LLM...")
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.7,
            max_output_tokens=2048
        )
        
        # Step 1: Load documents
        print("\n[INDEXING] Step 1: Loading documents from repository...")
        documents = await load_repository_documents(REPO_URL, temp_dir)
        
        if not documents:
            print("[INDEXING] ERROR: No documents loaded from repository")
            return
        
        # Step 2: Filter documents
        print("\n[INDEXING] Step 2: Filtering documents by file type...")
        filtered_docs = filter_documents(documents)
        print(f"[INDEXING] Filtered to {len(filtered_docs)} supported files")
        
        if not filtered_docs:
            print("[INDEXING] ERROR: No supported files found")
            return
        
        # Step 3: Split documents
        print("\n[INDEXING] Step 3: Splitting documents into chunks...")
        chunks = await split_documents(filtered_docs)
        
        if not chunks:
            print("[INDEXING] ERROR: No chunks created")
            return
        
        # Step 4: Generate embeddings
        print("\n[INDEXING] Step 4: Generating embeddings...")
        chunk_embeddings = await generate_embeddings(chunks)
        
        if not chunk_embeddings:
            print("[INDEXING] ERROR: No embeddings generated")
            return
        
        # Step 5: Create in-memory index
        print("\n[INDEXING] Step 5: Creating in-memory index...")
        file_index = create_in_memory_index(chunk_embeddings)
        
        print(f"\n[INDEXING] ✓ Indexing complete! Indexed {len(file_index)} files")
        
        # Step 6: Generate documentation
        print("\n" + "="*80)
        print("GENERATING DOCUMENTATION")
        print("="*80)
        
        # Analyze repo
        print("\n[DOCS_GEN] Analyzing repository structure...")
        repo_analysis = analyze_repository_structure(file_index)
        print(f"[DOCS_GEN] Technologies detected: {', '.join(repo_analysis['technologies'])}")
        print(f"[DOCS_GEN] File types: {dict(list(repo_analysis['file_types'].items())[:5])}")
        
        # Generate dynamic sections
        print("\n[DOCS_GEN] Generating dynamic sections...")
        sections_to_generate = generate_dynamic_sections(repo_analysis)
        print(f"[DOCS_GEN] Will generate {len(sections_to_generate)} sections")
        
        if not sections_to_generate:
            print("[DOCS_GEN] No sections to generate")
            return
        
        # Generate each section
        generated_docs = {}
        for i, section_config in enumerate(sections_to_generate, 1):
            print(f"\n[DOCS_GEN] ({i}/{len(sections_to_generate)}) Generating: {section_config['name']}...")
            try:
                content = await generate_section(
                    section_config["name"],
                    section_config["query"],
                    file_index,
                    llm
                )
                
                if content:
                    generated_docs[section_config["name"]] = content
                    print(f"[DOCS_GEN] ✓ Generated: {section_config['name']}")
                    
            except Exception as e:
                print(f"[DOCS_GEN] ✗ Error generating {section_config['name']}: {e}")
                continue
        
        # Step 7: Print documentation
        print("\n" + "="*80)
        print("GENERATED DOCUMENTATION")
        print("="*80)
        
        if generated_docs:
            print(f"\n📚 Generated {len(generated_docs)} sections:\n")
            
            # Print table of contents
            print("TABLE OF CONTENTS:")
            print("-" * 80)
            for i, section_name in enumerate(generated_docs.keys(), 1):
                print(f"{i}. {section_name}")
            
            print("\n" + "="*80 + "\n")
            
            # Print full documentation
            for section_name, content in generated_docs.items():
                print(content)
                print("\n" + "-"*80 + "\n")
            
            print("\n✓ Documentation generation complete!")
        else:
            print("\n✗ No documentation was generated")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # Remove temp directory
        if os.path.exists(temp_dir):
            print(f"\n[CLEANUP] Removing temporary directory...")
            try:
                import stat
                def handle_remove_error(func, path, exc_info):
                    try:
                        os.chmod(path, stat.S_IWUSR | stat.S_IRUSR | stat.S_IXUSR)
                        func(path)
                    except Exception as e:
                        pass
                
                shutil.rmtree(temp_dir, onerror=handle_remove_error)
                print(f"[CLEANUP] ✓ Cleaned up temporary directory")
            except Exception as cleanup_err:
                print(f"[CLEANUP] Warning: Could not clean up temp dir: {cleanup_err}")


if __name__ == "__main__":
    print("\n🚀 Starting AutoDoc Standalone Script...")
    asyncio.run(main())
    print("\n✅ Script completed!\n")



def should_process_file(file_path: str) -> bool:
    """Check if a file should be processed."""
    from pathlib import Path
    
    # Check if any excluded directory is in the path
    parts = Path(file_path).parts
    if any(part in EXCLUDED_DIRS for part in parts):
        return False
    
    # Check extension
    if file_path.endswith(tuple(SUPPORTED_EXTENSIONS)):
        return True
    
    return False


async def load_repository_documents(repo_url: str, temp_dir: str) -> list:
    """Load documents from the repository using GitLoader."""
    try:
        print(f"\n[INDEXING] Loading documents from repository: {repo_url}")
        
        # Try main branch first, then master
        for branch in ["main", "master"]:
            try:
                print(f"[INDEXING] Attempting to load from branch: {branch}")
                loader = GitLoader(
                    clone_url=repo_url,
                    repo_path=temp_dir,
                    branch=branch,
                    file_filter=lambda file_path: should_process_file(file_path)
                )
                documents = await asyncio.to_thread(loader.load)
                print(f"[INDEXING] Successfully loaded {len(documents)} documents from branch '{branch}'")
                if documents:
                    return documents
            except Exception as branch_err:
                print(f"[INDEXING] Failed to load from branch '{branch}': {branch_err}")
                continue
        
        print(f"[INDEXING] Warning: Could not load documents from any branch")
        return []
    except Exception as e:
        print(f"[INDEXING] Error loading repository documents: {e}")
        return []


def filter_documents(documents: list) -> list:
    """Filter documents based on supported file types."""
    filtered = []
    skipped = 0
    for doc in documents:
        file_path = doc.metadata.get('source', '')
        if should_process_file(file_path):
            filtered.append(doc)
            print(f"[INDEXING]   Including: {file_path}")
        else:
            skipped += 1
    
    if skipped > 0:
        print(f"[INDEXING]   Skipped {skipped} unsupported files")
    return filtered


async def split_documents(documents: list) -> list:
    """Split documents into chunks using RecursiveCharacterTextSplitter."""
    try:
        print(f"[INDEXING]   Splitting {len(documents)} documents into chunks...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(documents)
        print(f"[INDEXING]   Created {len(chunks)} chunks from {len(documents)} documents")
        return chunks
    except Exception as e:
        print(f"[INDEXING] Error splitting documents: {e}")
        return []


async def generate_embeddings(chunks: list) -> list:
    """Generate embeddings for document chunks."""
    try:
        print(f"[INDEXING]   Generating embeddings for {len(chunks)} chunks...")
        
        # Load model once
        print(f"[INDEXING]   Loading model: {EMBEDDING_MODEL}")
        embeddings_model = SentenceTransformer(EMBEDDING_MODEL)
        
        # Generate embeddings in batch
        texts = [chunk.page_content for chunk in chunks]
        embeddings_array = await asyncio.to_thread(
            embeddings_model.encode,
            texts,
            convert_to_tensor=False
        )
        
        # Combine chunks with their embeddings
        chunk_embeddings = []
        for chunk, embedding in zip(chunks, embeddings_array):
            chunk_embeddings.append((chunk, embedding.tolist()))
        
        print(f"[INDEXING]   Generated {len(chunk_embeddings)} embeddings successfully")
        return chunk_embeddings
    except Exception as e:
        print(f"[INDEXING] Error generating embeddings: {e}")
        return []


async def store_embeddings_in_db(
    project_id,
    chunk_embeddings: list,
    db
) -> int:
    """Store embeddings in the database, aggregating by file."""
    try:
        print(f"[INDEXING]   Storing {len(chunk_embeddings)} chunk embeddings in database...")
        
        # Delete existing embeddings for this project
        from sqlalchemy import text
        print(f"[INDEXING]   Clearing old embeddings for project...")
        await db.execute(
            text("DELETE FROM repo_files WHERE project_id = :project_id"),
            {"project_id": project_id}
        )
        await db.commit()
        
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
        
        print(f"[INDEXING]   Aggregating {len(file_embeddings)} unique files...")
        
        # Store one embedding per file (mean of all chunks)
        stored_count = 0
        for file_path, data in file_embeddings.items():
            try:
                # Calculate mean embedding
                embeddings_array = np.array(data['embeddings'])
                mean_embedding = np.mean(embeddings_array, axis=0).tolist()
                
                # Create RepoFile entry
                repo_file = RepoFile(
                    project_id=project_id,
                    file_path=file_path,
                    file_sha=data['file_sha'],
                    embedding=mean_embedding
                )
                
                db.add(repo_file)
                stored_count += 1
                print(f"[INDEXING]     Added {file_path} ({len(data['embeddings'])} chunks)")
                
            except Exception as e:
                print(f"[INDEXING]   Error storing embedding for {file_path}: {e}")
                continue
        
        # Commit all entries
        if stored_count > 0:
            await db.commit()
            print(f"[INDEXING]   Successfully stored {stored_count} file embeddings")
        
        return stored_count
        
    except Exception as e:
        print(f"[INDEXING] Error storing embeddings: {e}")
        await db.rollback()
        return 0


async def main():
    """Main function to clone, index, and generate docs."""
    
    print("\n" + "="*80)
    print("AutoDoc Standalone - Clone, Index, and Generate Documentation")
    print("="*80)
    
    # Create a temporary directory for the clone
    temp_dir = tempfile.mkdtemp(prefix="autodoc_repo_")
    print(f"\n[SETUP] Using temporary directory: {temp_dir}")
    
    db = None
    project_id = None
    
    try:
        # Step 1: Create database session
        print("\n[SETUP] Connecting to database...")
        db = AsyncSessionLocal()
        
        # Step 2: Create or get project
        project_id = uuid4()
        print(f"\n[SETUP] Creating project: {project_id}")
        project = Project(
            id=project_id,
            owner_id=uuid4(),  # Dummy owner
            github_repo_url=REPO_URL,
            repo_name="BioMedGPT",
            installation_id="standalone",
            main_branch="main",
            latest_commit_sha="unknown"
        )
        db.add(project)
        await db.commit()
        print(f"[SETUP] Project created successfully")
        
        # Step 3: Load documents
        print("\n[INDEXING] Step 1: Loading documents from repository...")
        documents = await load_repository_documents(REPO_URL, temp_dir)
        
        if not documents:
            print("[INDEXING] ERROR: No documents loaded from repository")
            return
        
        # Step 4: Filter documents
        print("\n[INDEXING] Step 2: Filtering documents by file type...")
        filtered_docs = filter_documents(documents)
        print(f"[INDEXING] Filtered to {len(filtered_docs)} supported files")
        
        if not filtered_docs:
            print("[INDEXING] ERROR: No supported files found")
            return
        
        # Step 5: Split documents
        print("\n[INDEXING] Step 3: Splitting documents into chunks...")
        chunks = await split_documents(filtered_docs)
        
        if not chunks:
            print("[INDEXING] ERROR: No chunks created")
            return
        
        # Step 6: Generate embeddings
        print("\n[INDEXING] Step 4: Generating embeddings...")
        chunk_embeddings = await generate_embeddings(chunks)
        
        if not chunk_embeddings:
            print("[INDEXING] ERROR: No embeddings generated")
            return
        
        # Step 7: Store embeddings
        print("\n[INDEXING] Step 5: Storing embeddings in database...")
        stored_count = await store_embeddings_in_db(project_id, chunk_embeddings, db)
        
        if stored_count == 0:
            print("[INDEXING] ERROR: No embeddings stored")
            return
        
        print(f"\n[INDEXING] ✓ Indexing complete! Indexed {stored_count} files")
        
        # Step 8: Generate documentation
        print("\n" + "="*80)
        print("GENERATING DOCUMENTATION")
        print("="*80)
        
        writer = DocWriter()
        
        # Analyze repo
        print("\n[DOCS_GEN] Analyzing repository structure...")
        repo_analysis = await writer.analyze_repository_structure(project_id, db)
        print(f"[DOCS_GEN] Analysis: {repo_analysis}")
        
        # Generate dynamic sections
        print("\n[DOCS_GEN] Generating dynamic sections...")
        sections_to_generate = await writer.generate_dynamic_sections(project_id, repo_analysis, db)
        print(f"[DOCS_GEN] Will generate {len(sections_to_generate)} sections")
        
        if not sections_to_generate:
            print("[DOCS_GEN] No sections to generate")
            return
        
        # Generate each section
        generated_docs = {}
        for i, section_config in enumerate(sections_to_generate, 1):
            print(f"\n[DOCS_GEN] ({i}/{len(sections_to_generate)}) Generating: {section_config['name']}...")
            try:
                content = await writer.generate_section(
                    project_id,
                    section_config["name"],
                    section_config["query"],
                    db
                )
                
                if content:
                    generated_docs[section_config["name"]] = content
                    print(f"[DOCS_GEN] ✓ Generated: {section_config['name']}")
                    
            except Exception as e:
                print(f"[DOCS_GEN] ✗ Error generating {section_config['name']}: {e}")
                continue
        
        # Step 9: Print documentation
        print("\n" + "="*80)
        print("GENERATED DOCUMENTATION")
        print("="*80)
        
        if generated_docs:
            print(f"\n📚 Generated {len(generated_docs)} sections:\n")
            
            # Print table of contents
            print("TABLE OF CONTENTS:")
            print("-" * 80)
            for i, section_name in enumerate(generated_docs.keys(), 1):
                print(f"{i}. {section_name}")
            
            print("\n" + "="*80 + "\n")
            
            # Print full documentation
            for section_name, content in generated_docs.items():
                print(content)
                print("\n" + "-"*80 + "\n")
            
            print("\n✓ Documentation generation complete!")
        else:
            print("\n✗ No documentation was generated")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # Cleanup
        if db:
            await db.close()
        
        # Remove temp directory
        if os.path.exists(temp_dir):
            print(f"\n[CLEANUP] Removing temporary directory...")
            try:
                import stat
                def handle_remove_error(func, path, exc_info):
                    try:
                        os.chmod(path, stat.S_IWUSR | stat.S_IRUSR | stat.S_IXUSR)
                        func(path)
                    except Exception as e:
                        print(f"Could not remove {path}: {e}")
                
                shutil.rmtree(temp_dir, onerror=handle_remove_error)
                print(f"[CLEANUP] ✓ Cleaned up temporary directory")
            except Exception as cleanup_err:
                print(f"[CLEANUP] Warning: Could not clean up temp dir: {cleanup_err}")


if __name__ == "__main__":
    print("\n🚀 Starting AutoDoc Standalone Script...")
    asyncio.run(main())
    print("\n✅ Script completed!\n")
