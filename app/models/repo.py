from sqlalchemy import Column, String, ForeignKey, DateTime, Integer, Text, Boolean
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship
from sqlalchemy.sql import text, func
from pgvector.sqlalchemy import Vector
from app.core.database import Base

class RepoFile(Base):
    __tablename__ = "repo_files"

    id = Column(UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()"))
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id"))
    
    file_path = Column(String, nullable=False)
    file_sha = Column(String, nullable=False)
    
    # 384 dimensions for Sentence Transformers (all-MiniLM-L6-v2)
    embedding = Column(Vector(384))
    
    last_updated = Column(DateTime(timezone=True), server_default=func.now())
    
    project = relationship("Project", back_populates="files")

class DocSection(Base):
    __tablename__ = "doc_sections"

    id = Column(UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()"))
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id"))
    
    section_name = Column(String, nullable=False)  # e.g., "API Overview", "Installation"
    content = Column(Text)  # The generated Markdown content
    
    is_dirty = Column(Boolean, default=False)  # Flag if needs regeneration
    last_generated = Column(DateTime(timezone=True))
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    project = relationship("Project", back_populates="sections")

class DocVersion(Base):
    __tablename__ = "doc_versions"

    id = Column(UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()"))
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id"))
    
    commit_sha = Column(String, nullable=False)
    version_num = Column(Integer, nullable=False)
    
    pdf_url = Column(String)
    markdown_url = Column(String)
    content_json = Column(JSONB)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    project = relationship("Project", back_populates="doc_versions")