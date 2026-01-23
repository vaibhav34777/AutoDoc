from sqlalchemy import Column, String, Boolean
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import text
from app.core.database import Base

class User(Base):
    __tablename__ = "users"

    # We use server_default=text("uuid_generate_v4()") to let Postgres handle ID generation
    id = Column(UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()"))
    email = Column(String, unique=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    full_name = Column(String)
    is_active = Column(Boolean, default=True)
    
    # Relationship to Projects
    projects = relationship("Project", back_populates="owner")