"""FastAPI application entry point and HTTP endpoints."""

from pathlib import Path
import sys

# Ensure project root is in sys.path when running via uvicorn directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from app import __version__
from app.config import settings
from app.models import ChatRequest, HealthResponse, SupportResponse
from app.observability.logger import logger

app = FastAPI(
    title=settings.APP_NAME,
    version=__version__,
    description="Reliable RAG Support Agent for Aster & Row ecommerce.",
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handles request validation errors with clean JSON response."""
    logger.warning(f"Request validation error on {request.url.path}: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "details": exc.errors(),
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global catch-all error handler ensuring no internal stack traces leak to users."""
    logger.error(f"Unhandled error processing {request.method} {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred while processing your request.",
        },
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Health check endpoint returning service status and operational snapshot timestamp."""
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=__version__,
        snapshot_at=settings.SNAPSHOT_AT,
    )


from app.agent.orchestrator import AgentOrchestrator

orchestrator = AgentOrchestrator()


@app.post("/chat", response_model=SupportResponse, tags=["Chat"])
async def chat_endpoint(request: ChatRequest) -> SupportResponse:
    """Customer support chat endpoint handling RAG queries, order lookup, and session memory."""
    return await orchestrator.handle_message(request)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.api:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
