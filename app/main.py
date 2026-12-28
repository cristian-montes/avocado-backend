"""FastAPI application entrypoint."""
import io
import logging
from typing import List

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from PIL.Image import DecompressionBombError

from app import config
from app.auth import verify_clerk_user
from app.inference import predict_images
from app.inference.transforms import strip_exif
from app.model import model_is_loaded
from app.rate_limit import limiter
from app import usage

logger = logging.getLogger(__name__)

MAX_IMAGES_PER_REQUEST = config.MAX_IMAGES_PER_REQUEST

app = FastAPI()


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    """Reject oversized request bodies BEFORE FastAPI parses/spools multipart.

    Content-Length is a hint; if present and too large we 413 early. (Chunked
    uploads without Content-Length are still bounded by per-file caps downstream.)
    """
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > config.MAX_REQUEST_BYTES:
                return JSONResponse(status_code=413, content={"detail": "Request too large"})
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length"})
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

from app.admin import router as admin_router  # noqa: E402

app.include_router(admin_router)


@app.get("/")
def home():
    return {
        "status": "Avocado API is running",
        "model_loaded": model_is_loaded(),
    }


def _decode_image(file: UploadFile) -> Image.Image:
    """Validate and decode a single upload into a clean RGB PIL image."""
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Unsupported image type")

    contents = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(contents) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large")

    with Image.open(io.BytesIO(contents)) as image:
        image.verify()
    with Image.open(io.BytesIO(contents)) as image:
        # Hard pixel cap checked before full decode/resize (L1).
        if image.width * image.height > config.MAX_IMAGE_PIXELS:
            raise HTTPException(status_code=413, detail="Image dimensions too large")
        return strip_exif(image)


@app.get("/usage")
def usage_status(user_id: str = Depends(verify_clerk_user)):
    """Return today's scan allowance for the authenticated user (no increment)."""
    return usage.get_usage(user_id)


@app.post("/predict")
async def predict(
    files: List[UploadFile] = File(...),
    user_id: str = Depends(verify_clerk_user),
):
    limiter.check(user_id)
    if len(files) > MAX_IMAGES_PER_REQUEST:
        raise HTTPException(
            status_code=413,
            detail=f"Maximum {MAX_IMAGES_PER_REQUEST} images per request",
        )

    # Daily credits (bill protection). Counts one scan; 429 when exhausted.
    try:
        credits_remaining = usage.check_and_increment(user_id)
    except usage.DailyLimitExceeded:
        raise HTTPException(
            status_code=429,
            detail="You've reached today's limit. Come back tomorrow.",
        )

    try:
        pil_images = [_decode_image(f) for f in files]
        result = predict_images(pil_images)
        result["credits_remaining"] = credits_remaining
        return result
    except HTTPException:
        raise
    except (DecompressionBombError, UnidentifiedImageError, OSError) as e:
        logger.info("Rejected invalid image upload: %s", type(e).__name__)
        raise HTTPException(status_code=400, detail="Invalid image") from e
    except Exception as e:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed") from e
