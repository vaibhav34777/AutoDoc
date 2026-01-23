from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "AutoDoc API"
    DATABASE_URL: str
    GITHUB_WEBHOOK_SECRET: str
    
    # JWT Configuration
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    # GitHub App Configuration
    GITHUB_APP_ID: str = ""
    GITHUB_APP_NAME: str = ""
    GITHUB_APP_TOKEN: str = ""
    
    # Google API Configuration for LangChain & Embeddings
    GOOGLE_API_KEY: str = ""
    
    # Background Task Configuration
    REDIS_URL: str = "redis://localhost:6379"
    CELERY_BROKER_URL: str = "redis://localhost:6379"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379"

    class Config:
        env_file = ".env"

settings = Settings()