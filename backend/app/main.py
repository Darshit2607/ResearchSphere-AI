from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.routes import router
from app.core.config import settings
from app.core.errors import Problem
from app.db import Base, engine
from app.services.documents import resume


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings().upload_dir.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="indexer") as pool:
        app.state.pool = pool
        resume(pool)
        yield


app = FastAPI(title="ResearchSphere AI", version="1.0", lifespan=lifespan)
app.include_router(router)


@app.exception_handler(Problem)
async def problem_handler(_, exc):
    return JSONResponse({"error": exc.message}, status_code=exc.status)


@app.exception_handler(RequestValidationError)
async def validation_handler(_, exc):
    errors = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
    return JSONResponse({"error": " ".join(errors)}, status_code=422)


@app.exception_handler(HTTPException)
async def http_handler(_, exc):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)


@app.exception_handler(Exception)
async def unexpected_handler(_, exc):
    return JSONResponse(
        {
            "error": "The operation failed. Check local storage and service configuration."
        },
        status_code=500,
    )


@app.middleware("http")
async def local_browser_requests(request: Request, call_next):
    origin = request.headers.get("origin")
    allowed = [*settings().cors_origins, str(request.base_url).rstrip("/")]
    if origin and origin not in allowed:
        return JSONResponse({"error": "Origin is not permitted."}, status_code=403)
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings().cors_origins,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)
