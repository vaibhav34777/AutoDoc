"""RAG-based Documentation Writer Service using LangChain and pgvector"""

from uuid import UUID
from typing import Optional, List, Dict
import asyncio
import json

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, text as sql_text

from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.models.repo import RepoFile, DocSection
from app.models.project import Project
from sentence_transformers import SentenceTransformer


class DocWriter:
    """
    RAG-based documentation writer using LangChain.
    Retrieves relevant code snippets and generates documentation sections.
    """
    
    def __init__(self, google_api_key: Optional[str] = None):
        """Initialize the DocWriter with Google API credentials."""
        self.api_key = google_api_key or settings.GOOGLE_API_KEY
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=self.api_key,
            temperature=0.7,
            max_output_tokens=2048
        )
    
    async def analyze_repository_structure(
        self,
        project_id: UUID,
        db: AsyncSession
    ) -> Dict:
        """
        Analyze the actual repository structure to understand what it contains.
        
        Args:
            project_id: The project ID
            db: AsyncSession for database operations
            
        Returns:
            Dictionary with analysis of repo structure and content types
        """
        try:
            # Get all indexed files
            result = await db.execute(
                select(RepoFile).where(RepoFile.project_id == project_id)
            )
            repo_files = result.scalars().all()
            
            if not repo_files:
                return {"has_files": False}
            
            # Analyze file types and structure
            file_types = {}
            directories = set()
            file_list = []
            
            for file_obj in repo_files:
                path = file_obj.file_path
                file_list.append(path)
                
                # Extract file extension
                if '.' in path:
                    ext = path.split('.')[-1]
                    file_types[ext] = file_types.get(ext, 0) + 1
                
                # Extract directory
                if '/' in path or '\\' in path:
                    sep = '/' if '/' in path else '\\'
                    dir_path = sep.join(path.split(sep)[:-1])
                    directories.add(dir_path)
            
            # Detect repo type and technologies
            repo_analysis = {
                "has_files": True,
                "total_files": len(repo_files),
                "file_types": file_types,
                "main_directories": sorted(list(directories))[:10],
                "technologies": self._detect_technologies(file_types),
                "has_readme": any('readme' in f.lower() for f in file_list),
                "has_tests": any('test' in f.lower() for f in file_list),
                "has_config": any(f.lower().endswith(('.yml', '.yaml', '.json', '.toml', '.ini')) for f in file_list),
            }
            
            print(f"[DOCS_GEN] Repository Analysis: {json.dumps(repo_analysis, default=str)}")
            return repo_analysis
            
        except Exception as e:
            print(f"Error analyzing repository: {e}")
            return {"has_files": False}
    
    def _detect_technologies(self, file_types: Dict) -> List[str]:
        """Detect what technologies the project uses based on file types."""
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
        if any(ext in file_types for ext in ['rb']):
            techs.append('Ruby')
        if any(ext in file_types for ext in ['php']):
            techs.append('PHP')
        
        return techs
    
    async def generate_dynamic_sections(
        self,
        project_id: UUID,
        repo_analysis: Dict,
        db: AsyncSession
    ) -> List[Dict]:
        """
        Generate section configurations based on actual repo structure.
        Don't use fixed sections - generate what makes sense for THIS repo.
        
        Args:
            project_id: The project ID
            repo_analysis: Analysis of repository structure
            db: AsyncSession for database operations
            
        Returns:
            List of section configs to generate
        """
        if not repo_analysis.get("has_files"):
            return []
        
        sections = []
        
        # Always include overview of the project
        sections.append({
            "name": "Project Overview",
            "query": "project structure purpose main functionality what does this project do",
            "description": "High-level overview of the project, its purpose, and main components"
        })
        
        # If it has Python - include Python-specific docs
        if 'Python' in repo_analysis.get("technologies", []):
            sections.append({
                "name": "Python Modules & Architecture",
                "query": "Python modules classes functions architecture how is code organized",
                "description": "Python-specific architecture and module organization"
            })
        
        # If it has JavaScript/TypeScript - include JS-specific docs
        if 'JavaScript/TypeScript' in repo_analysis.get("technologies", []):
            sections.append({
                "name": "Frontend/Node.js Structure",
                "query": "JavaScript TypeScript React Vue components modules how to use",
                "description": "JavaScript/TypeScript code organization and components"
            })
        
        # If it has tests - document testing
        if repo_analysis.get("has_tests"):
            sections.append({
                "name": "Testing & Quality",
                "query": "tests testing test files how to run tests test coverage",
                "description": "Testing strategy and how to run tests"
            })
        
        # If it has config files - document setup
        if repo_analysis.get("has_config"):
            sections.append({
                "name": "Setup & Configuration",
                "query": "configuration setup install dependencies requirements how to setup environment",
                "description": "How to set up and configure the project"
            })
        
        # If it has README - note it exists
        if repo_analysis.get("has_readme"):
            sections.append({
                "name": "Core Functionality Guide",
                "query": "main features functionality usage examples how to use this project",
                "description": "Guide to using the project's main features"
            })
        
        # Always include contributing guide
        sections.append({
            "name": "Development & Contributing",
            "query": "development workflow how to contribute code style conventions pull requests",
            "description": "Guidelines for contributing to the project"
        })
        
        print(f"[DOCS_GEN] Generated {len(sections)} dynamic sections based on repo analysis")
        return sections
    
    async def retrieve_code_snippets(
        self, 
        project_id: UUID, 
        query: str, 
        db: AsyncSession,
        top_k: int = 5
    ) -> List[dict]:
        """
        Retrieve the top K most relevant code snippets for a query.
        
        Args:
            project_id: The project ID
            query: The search query
            db: AsyncSession for database operations
            top_k: Number of snippets to retrieve
            
        Returns:
            List of code snippet dictionaries with file path and content
        """
        try:
            # Query for similar embeddings using raw SQL with cosine distance
            from sqlalchemy import text as sql_text
            from sentence_transformers import SentenceTransformer
            
            # Generate query embedding
            embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')
            query_embedding = await asyncio.to_thread(
                embeddings_model.encode,
                query,
                convert_to_tensor=False
            )
            
            # Execute similarity search with pgvector casting
            result = await db.execute(
                sql_text("""
                    SELECT id, file_path, file_sha, embedding <-> :query_embedding::vector AS distance
                    FROM repo_files
                    WHERE project_id = :project_id
                    ORDER BY embedding <-> :query_embedding::vector
                    LIMIT :top_k
                """),
                {
                    "query_embedding": str(query_embedding.tolist()),
                    "project_id": project_id,
                    "top_k": top_k
                }
            )
            
            rows = result.fetchall()
            snippets = []
            
            for row in rows:
                snippets.append({
                    "file_path": row[1],
                    "file_sha": row[2],
                    "relevance_score": 1 - row[3]  # Convert distance to similarity
                })
            
            return snippets
        except Exception as e:
            print(f"Error retrieving code snippets: {e}")
            return []
    
    async def generate_section(
        self,
        project_id: UUID,
        section_name: str,
        query: str,
        db: AsyncSession
    ) -> str:
        """
        Generate a documentation section using RAG.
        
        Args:
            project_id: The project ID
            section_name: Name of the section to generate (e.g., "API Overview")
            query: Query to find relevant code
            db: AsyncSession for database operations
            
        Returns:
            Generated Markdown string for the section
        """
        try:
            print(f"Generating section: {section_name}")
            
            # Retrieve relevant code snippets
            snippets = await self.retrieve_code_snippets(project_id, query, db)
            
            if not snippets:
                return f"# {section_name}\n\nNo relevant code snippets found for this section."
            
            # Format snippets for the prompt
            snippets_text = "## Relevant Code Snippets\n\n"
            for snippet in snippets:
                snippets_text += f"**File:** `{snippet['file_path']}`\n"
                snippets_text += f"**Relevance:** {snippet['relevance_score']:.2%}\n\n"
            
            # Create the prompt template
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
            
            # Generate the section
            chain = prompt_template | self.llm
            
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
            return f"# {section_name}\n\nError generating documentation: {str(e)}"
    
    async def generate_all_sections(
        self,
        project_id: UUID,
        section_configs: List[dict],
        db: AsyncSession
    ) -> dict:
        """
        Generate multiple documentation sections in parallel.
        
        Args:
            project_id: The project ID
            section_configs: List of {"name": str, "query": str} dicts
            db: AsyncSession for database operations
            
        Returns:
            Dictionary mapping section names to generated content
        """
        tasks = []
        for config in section_configs:
            task = self.generate_section(
                project_id,
                config["name"],
                config["query"],
                db
            )
            tasks.append(task)
        
        results = await asyncio.gather(*tasks)
        
        return {
            config["name"]: content
            for config, content in zip(section_configs, results)
        }
