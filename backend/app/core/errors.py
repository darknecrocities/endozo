from __future__ import annotations

import uuid
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse


class ProblemDetailError(Exception):
    def __init__(self, status_code: int, title: str, detail: str, error_type: str = "about:blank") -> None:
        self.status_code = status_code
        self.title = title
        self.detail = detail
        self.error_type = error_type
        super().__init__(detail)


def register_error_handlers(app: FastAPI) -> None:
    @app.middleware("http")
    async def correlation_id_middleware(request: Request, call_next):
        corr_id = request.headers.get("X-Correlation-ID") or str(uuid.uuid4())
        request.state.correlation_id = corr_id
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = corr_id
        return response

    @app.exception_handler(ProblemDetailError)
    async def problem_detail_handler(request: Request, exc: ProblemDetailError):
        return JSONResponse(
            status_code=exc.status_code,
            media_type="application/problem+json",
            content={
                "type": exc.error_type,
                "title": exc.title,
                "status": exc.status_code,
                "detail": exc.detail,
                "instance": str(request.url.path),
                "correlation_id": getattr(request.state, "correlation_id", None),
            },
        )

    @app.exception_handler(HTTPException)
    async def http_exc_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            media_type="application/problem+json",
            content={
                "type": "about:blank",
                "title": "Request Error",
                "status": exc.status_code,
                "detail": str(exc.detail),
                "instance": str(request.url.path),
                "correlation_id": getattr(request.state, "correlation_id", None),
            },
        )
