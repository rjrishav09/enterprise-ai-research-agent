import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.api.routes import router
from app.config import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("startup")

settings = get_settings()
app = FastAPI(title=settings.app_name)

logger.info("=" * 60)
logger.info(f"LLM_PROVIDER active: {settings.llm_provider}")
if settings.llm_provider == "groq":
    key_status = "SET" if settings.groq_api_key else "MISSING!"
    logger.info(f"GROQ_API_KEY: {key_status}  |  model: {settings.groq_model}")
elif settings.llm_provider == "anthropic":
    key_status = "SET" if settings.anthropic_api_key else "MISSING!"
    logger.info(f"ANTHROPIC_API_KEY: {key_status}  |  model: {settings.anthropic_model}")
else:
    logger.info("Running in MOCK mode — set LLM_PROVIDER=groq (or anthropic) in .env for real answers")
logger.info(f"CHUNK_SIZE_TOKENS: {settings.chunk_size_tokens}  |  TOP_K: {settings.top_k}  |  RELEVANCE_THRESHOLD: {settings.relevance_threshold}")
logger.info("=" * 60)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")

# Serve the simple demo frontend
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")