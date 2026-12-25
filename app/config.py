"""Centralized configuration loaded from environment variables."""
import os

from PIL import Image

# Upload / input limits
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "25000000"))
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
MAX_IMAGES_PER_REQUEST = int(os.getenv("MAX_IMAGES_PER_REQUEST", "4"))
# Hard cap on the whole multipart body (rejected before parsing). Allows per-file
# overhead (headers/boundaries); roughly per-file cap * max images + slack.
MAX_REQUEST_BYTES = int(
    os.getenv("MAX_REQUEST_BYTES", str(MAX_UPLOAD_BYTES * MAX_IMAGES_PER_REQUEST + (1024 * 1024)))
)

# CORS
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]

# Clerk / JWT
JWKS_URL = os.getenv("CLERK_JWKS_URL")
JWT_ISSUER = os.getenv("CLERK_JWT_ISSUER")

# Model artifact
MODEL_SHA256 = os.getenv("MODEL_SHA256")
MODEL_GCS_URI = os.getenv("MODEL_GCS_URI")
MODEL_PATH = os.getenv("MODEL_PATH", "/tmp/model.pth")
RFDETR_DOWNLOAD_DIR = os.getenv("RFDETR_DOWNLOAD_DIR", "/tmp/rfdetr")

# Base RF-DETR pretrain (needed only to construct the model, then overwritten).
# Downloaded from GCS at runtime into RFDETR_DOWNLOAD_DIR, so it is NOT baked
# into the container image.
MODEL_BASE_GCS_URI = os.getenv("MODEL_BASE_GCS_URI")
MODEL_BASE_FILENAME = os.getenv("MODEL_BASE_FILENAME", "rf-detr-small.pth")
# Integrity hash for the base pretrain (same treatment as the fine-tuned weights).
MODEL_BASE_SHA256 = os.getenv("MODEL_BASE_SHA256")

# Rate limiting
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "20"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "3600"))

# Daily usage credits (Firestore-backed). Bill protection for open signup.
DAILY_PER_USER = int(os.getenv("DAILY_PER_USER", "5"))
DAILY_GLOBAL = int(os.getenv("DAILY_GLOBAL", "300"))

# Admin tool
# Comma-separated Clerk subs allowed to use /admin. Empty = no admins (safe default).
ADMIN_USER_IDS = [
    u.strip() for u in os.getenv("ADMIN_USER_IDS", "").split(",") if u.strip()
]
# Private GCS bucket for uploaded training images.
IMAGES_BUCKET = os.getenv("IMAGES_BUCKET", "avocado-ripeness-images")
