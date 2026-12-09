"""FastAPI application entry point and sanitized middleware."""

import logging
import re
import threading
from collections.abc import Awaitable, Callable
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse, Response

from app.api.errors import APIError
from app.api.rate_limit import RedisRateLimiter, RequestRateLimiter
from app.api.routes import router
from app.api.runtime import ApiRuntime, build_runtime
from app.config import Settings, settings

logger = logging.getLogger(__name__)
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")


def create_app(
    *,
    app_settings: Settings = settings,
    runtime_factory: Callable[[], ApiRuntime] | None = None,
    rate_limiter: RequestRateLimiter | None = None,
) -> FastAPI:
    """Create the API with overrideable runtime dependencies for integration tests."""
    app = FastAPI(
        title="AutoClinic",
        description=(
            "Administrative appointment support for clinics and service businesses."
        ),
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(app_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )
    lock = threading.Lock()
    runtime: ApiRuntime | None = None
    factory = runtime_factory or (lambda: build_runtime(app_settings))
    app.state.rate_limiter = rate_limiter or RedisRateLimiter(app_settings.redis_url)
    app.state.admin_token = app_settings.admin_token

    def get_runtime() -> ApiRuntime:
        nonlocal runtime
        if runtime is None:
            with lock:
                if runtime is None:
                    runtime = factory()
        return runtime

    app.state.get_runtime = get_runtime
    app.include_router(router)

    @app.middleware("http")
    async def request_id_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        supplied = request.headers.get("X-Request-ID", "")
        request_id = (
            supplied
            if _REQUEST_ID_PATTERN.fullmatch(supplied)
            else str(uuid4())
        )
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
        return _error_response(
            request,
            exc.status_code,
            exc.code,
            exc.message,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        del exc
        return _error_response(
            request, 422, "validation_error", "Request validation failed"
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return _error_response(request, exc.status_code, "http_error", "Request failed")

    @app.exception_handler(Exception)
    async def unexpected_error_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.error(
            "Unhandled API error request_id=%s exception_type=%s",
            getattr(request.state, "request_id", "unknown"),
            type(exc).__name__,
        )
        return _error_response(
            request, 500, "internal_error", "An unexpected error occurred"
        )

    @app.get("/api/health", tags=["health"])
    def health() -> dict[str, str]:
        """Report that the API process is responsive."""
        return {"status": "ok"}

    return app


def _error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    *,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "unknown")
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": request_id,
            }
        },
        headers=headers,
    )


app = create_app()
