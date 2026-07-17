import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.server.routes import router
from src.server.ws import ws_router, broadcast_stats
from src.server.models import router as models_router

STATIC_DIR = Path(__file__).resolve().parent.parent / "frontend" / "static"

_no_cache = {"Cache-Control": "no-store, must-revalidate", "Pragma": "no-cache"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(broadcast_stats())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(title="Video Analytics", lifespan=lifespan)


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html", headers=_no_cache)


@app.get("/static/{path:path}")
async def static_files(path: str):
    file = STATIC_DIR / path
    if not file.exists() or not file.is_file():
        from fastapi.responses import JSONResponse
        return JSONResponse({"error": "Not found"}, status_code=404)
    return FileResponse(str(file), headers=_no_cache)


app.include_router(router)
app.include_router(ws_router)
app.include_router(models_router)


def main() -> None:
    uvicorn.run("src.main:app", host="127.0.0.1", port=8000, reload=True,
                reload_dirs=[str(_project_root)], reload_excludes=["models/*.pt"])


if __name__ == "__main__":
    main()
