"""DRScreen FastAPI Backend entrypoint."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.database import init_db
from app.routers import health, push, reports, screenings


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="DRScreen API",
        version="1.0.0",
        description=(
            "Offline-first Diabetic Retinopathy screening sync API with Groq RAG "
            "clinical reporting, ReportLab PDF export, and VAPID Web Push alerts."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(screenings.router)
    app.include_router(reports.router)
    app.include_router(push.router)

    return app


app = create_app()
