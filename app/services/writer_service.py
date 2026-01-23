"""RAG-based Documentation Writer Service using LangChain and pgvector"""

from uuid import UUID
from typing import Optional, List
import asyncio

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.models.repo import RepoFile, DocSection
from app.models.project import Project


class DocWriter:
    """
    RAG-based documentation writer using LangChain.
    Retrieves relevant code snippets and generates documentation sections.
    """
    
    def __init__(self, google_api_key: Optional[str] = None):
        """Initialize the DocWriter with Google API credentials."""
        self.api_key = google_api_key or settings.GOOGLE_API_KEY
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-pro",
            google_api_key=self.api_key,
            temperature=0.7,
            max_output_tokens=2048
        )
    
    async def get_retriever(self, project_id: UUID, db: AsyncSession):
        """
        Create a retriever from pgvector for the project's embeddings.
        
        Args:
            project_id: The project ID
            db: AsyncSession for database operations
            
        Returns:
            A LangChain retriever object
        """
        try:
            # Get database connection string from settings
            connection_string = settings.DATABASE_URL
            
            # Create PGVector retriever with the project's embeddings
            # We'll use SQL-based filtering to get only embeddings for this project
            vectorstore = PGVector(
                collection_name=f"project_{project_id}",
                connection_string=connection_string,
                embedding_function=None,  # We use existing embeddings
                use_jsonb=False
            )
            
            # Return a retriever that fetches top 5 results
            retriever = vectorstore.as_retriever(
                search_kwargs={"k": 5, "filter": {"project_id": str(project_id)}}
            )
            return retriever
        except Exception as e:
            print(f"Error creating retriever: {e}")
            return None
    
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
