from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "AutoDoc API"
    DATABASE_URL: str
    GITHUB_WEBHOOK_SECRET: str

    class Config:
        env_file = ".env"

settings = Settings()