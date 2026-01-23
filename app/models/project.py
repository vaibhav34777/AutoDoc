from sqlalchemy import Column, String, Integer, ForeignKey, DateTime, BigInteger
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import text, func
from app.core.database import Base

class Project(Base):
    __tablename__ = "projects"

    id = Column(UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()"))
    owner_id = Column(UUID(as_uuid=True), ForeignKey("users.id"))
    
    github_repo_url = Column(String, nullable=False)
    github_repo_id = Column(BigInteger, unique=True, nullable=False)
    repo_name = Column(String, nullable=False)
    installation_id = Column(BigInteger, nullable=False)
    
    main_branch = Column(String, default="main")
    latest_commit_sha = Column(String)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    owner = relationship("User", back_populates="projects")
    files = relationship("RepoFile", back_populates="project")
    sections = relationship("DocSection", back_populates="project")
    doc_versions = relationship("DocVersion", back_populates="project")