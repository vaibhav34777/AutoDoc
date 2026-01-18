from fastapi import FastAPI
from sqlalchemy import text
from app.core.database import engine
from contextlib import asynccontextmanager

# Lifecycle Manager: Checks DB connection on app startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Starting up... Checking DB connection...")
    try:
        async with engine.begin() as conn:
            # Simple test query
            await conn.execute(text("SELECT 1"))
        print("✅ Database connection successful!")
    except Exception as e:
        print(f"❌ Database connection failed: {e}")
    yield
    print("🛑 Shutting down...")

app = FastAPI(title="AutoDoc API", lifespan=lifespan)

@app.get("/")
def read_root():
    return {"message": "AutoDoc Backend is Running", "status": "Healthy"}

# To run manually: uvicorn app.main:app --reload