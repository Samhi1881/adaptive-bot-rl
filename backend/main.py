"""FastAPI application.  Run:  uvicorn backend.main:app --port 8000"""
from __future__ import annotations

import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.services.common import DataUnavailable


def create_app() -> FastAPI:
    from backend.api.routes import router
    app = FastAPI(title="Adaptive bot-traffic RL", version="0.5.0")
    # Extra allowed browser origins (e.g. a GitHub Codespaces forwarded URL): BOTRL_CORS_ORIGINS="https://x-3000.app.github.dev,..."
    extra = [o.strip() for o in os.environ.get("BOTRL_CORS_ORIGINS", "").split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", *extra],
        allow_origin_regex=r"^https://[a-zA-Z0-9-]+-3000\.app\.github\.dev$",
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(KeyError)
    async def _nf(_: Request, e: KeyError):
        return JSONResponse({"detail": str(e).strip("'\"")}, status_code=404)

    @app.exception_handler(FileNotFoundError)
    async def _fnf(_: Request, e: FileNotFoundError):
        return JSONResponse({"detail": str(e)}, status_code=404)

    @app.exception_handler(ValueError)
    async def _ve(_: Request, e: ValueError):
        return JSONResponse({"detail": str(e)}, status_code=400)

    @app.exception_handler(DataUnavailable)
    async def _du(_: Request, e: DataUnavailable):
        return JSONResponse({"detail": str(e)}, status_code=409)

    app.include_router(router)
    return app


app = create_app()
