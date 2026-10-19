"""FastAPI backend for the Gemma 4 hackathon demo.

On startup it resolves the Gemma 4 model id from Cerebras /v1/models and logs it.
Serves the vanilla-JS frontend same-origin via StaticFiles (no CORS needed).
"""

import base64
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.llm import get_client, resolve_model_id, run_pipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("gemm4hack")

BASE_DIR = Path(__file__).parent
REFERENCE_PATH = BASE_DIR / "reference.jpg"
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "samples"
SAMPLE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FRAME_CHARS = 8_000_000
BASE64_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")


def _load_reference_uri() -> str:
    b64 = base64.b64encode(REFERENCE_PATH.read_bytes()).decode()
    return f"data:image/jpeg;base64,{b64}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.client = get_client()
    app.state.model_id = await resolve_model_id()
    app.state.reference_uri = _load_reference_uri()
    logger.info("Resolved Gemma 4 model id: %s", app.state.model_id)
    logger.info("Loaded reference chart: %s", REFERENCE_PATH.name)
    yield


app = FastAPI(title="gemm4hack", lifespan=lifespan)


class AnalyzeRequest(BaseModel):
    frame: str  # JPEG data URI (or bare base64) of the current webcam frame


def _validate_frame(frame: str) -> str:
    """Normalize/validate the request frame and reject oversized payloads."""
    frame = frame.strip()
    if not frame:
        raise HTTPException(status_code=422, detail="frame is required")
    if len(frame) > MAX_FRAME_CHARS:
        raise HTTPException(
            status_code=413, detail=f"frame exceeds {MAX_FRAME_CHARS} characters"
        )
    if frame.startswith("data:"):
        try:
            header, payload = frame.split(",", 1)
        except ValueError:
            raise HTTPException(status_code=422, detail="malformed data URI") from None
        if not header.startswith("data:image/") or ";base64" not in header:
            raise HTTPException(
                status_code=422, detail="frame must be a base64 image data URI"
            )
    else:
        payload = frame
    if not BASE64_RE.fullmatch(payload):
        raise HTTPException(
            status_code=422, detail="frame must be base64 or a base64 image data URI"
        )
    return frame


@app.get("/health")
async def health():
    return {"status": "ok", "model_id": app.state.model_id}


@app.get("/samples")
async def samples():
    """List sample images (served from static/samples/) for the no-webcam fallback."""
    if not SAMPLES_DIR.exists():
        return {"images": []}
    names = sorted(
        p.name for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in SAMPLE_EXTS
    )
    return {"images": [f"/samples/{n}" for n in names]}


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    frame = _validate_frame(req.frame)
    try:
        return await run_pipeline(
            app.state.client, app.state.model_id, frame, app.state.reference_uri
        )
    except Exception as e:  # keep the frontend loop alive on transient errors
        logger.warning("analyze failed: %s", e)
        return {
            "agents": [],
            "final": {
                "decision": "error",
                "narration": str(e),
                "confidence": 0,
                "notes": "",
            },
            "total_ms": 0,
        }


# Mount LAST so explicit API routes above take precedence over the static catch-all.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
