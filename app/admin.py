"""Admin tool API — batches, image upload, image listing.

Admin-only: every route requires a valid Clerk JWT AND the caller's `sub` to be in
ADMIN_USER_IDS. Non-admins get 403. This is NOT exposed to normal app users.

Data:
- images stored in GCS private bucket (bucket IMAGES_BUCKET), path
  raw/{batch_id}/{sample_tag or _unassigned}/{uuid}.jpg
- Firestore collections: batches, images (labels/export added in later steps).
"""
import io
import logging
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image

from app import config
from app.auth import verify_clerk_user
from app.inference.transforms import strip_exif

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])

_fs_client = None
_gcs_client = None


def _db():
    global _fs_client
    if _fs_client is None:
        from google.cloud import firestore

        _fs_client = firestore.Client()
    return _fs_client


def _gcs():
    global _gcs_client
    if _gcs_client is None:
        from google.cloud import storage

        _gcs_client = storage.Client()
    return _gcs_client


def require_admin(user_id: str = Depends(verify_clerk_user)) -> str:
    """Allow only Clerk subs in ADMIN_USER_IDS. Empty list = locked (403)."""
    if not config.ADMIN_USER_IDS or user_id not in config.ADMIN_USER_IDS:
        raise HTTPException(status_code=403, detail="Admin access required")
    return user_id


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_and_clean(file: UploadFile) -> Image.Image:
    """Same validation as /predict: type, size, decode, pixel cap, EXIF strip."""
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Unsupported image type")
    contents = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(contents) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large")
    with Image.open(io.BytesIO(contents)) as im:
        im.verify()
    with Image.open(io.BytesIO(contents)) as im:
        if im.width * im.height > config.MAX_IMAGE_PIXELS:
            raise HTTPException(status_code=413, detail="Image dimensions too large")
        return strip_exif(im)


@router.post("/batches")
def create_batch(
    payload: dict,
    admin: str = Depends(require_admin),
) -> dict:
    """Create a batch (a shooting session). Body: {label, notes?, location?, lighting_conditions?}"""
    label = (payload or {}).get("label")
    if not label:
        raise HTTPException(status_code=400, detail="label is required")
    batch_id = uuid.uuid4().hex
    doc = {
        "batch_id": batch_id,
        "label": label,
        "notes": payload.get("notes", ""),
        "location": payload.get("location", ""),
        "lighting_conditions": payload.get("lighting_conditions", ""),
        "collector": admin,
        "image_count": 0,
        "created_at": _now(),
        "schema_version": 1,
    }
    _db().collection("batches").document(batch_id).set(doc)
    return {"batch_id": batch_id, "created_at": doc["created_at"]}


@router.post("/upload")
async def upload_images(
    batch_id: str = Form(...),
    sample_tag: Optional[str] = Form(None),
    source: str = Form("other"),
    lighting: str = Form("unknown"),
    background: str = Form("unknown"),
    files: List[UploadFile] = File(...),
    admin: str = Depends(require_admin),
) -> dict:
    """Upload up to N images into a batch. Validates, strips EXIF, stores to GCS,
    creates image docs. Returns created image records."""
    batch_ref = _db().collection("batches").document(batch_id)
    if not batch_ref.get().exists:
        raise HTTPException(status_code=404, detail="Batch not found")

    bucket = _gcs().bucket(config.IMAGES_BUCKET)
    sample_part = sample_tag.strip() if sample_tag and sample_tag.strip() else "_unassigned"
    created = []

    for file in files:
        img = _validate_and_clean(file)
        image_id = uuid.uuid4().hex
        object_path = f"raw/{batch_id}/{sample_part}/{image_id}.jpg"

        # Re-encode cleaned RGB to JPEG bytes.
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        data = buf.getvalue()

        blob = bucket.blob(object_path)
        blob.upload_from_string(data, content_type="image/jpeg")

        doc = {
            "image_id": image_id,
            "batch_id": batch_id,
            "sample_tag": sample_tag or None,
            "gcs_path": object_path,
            "width": img.width,
            "height": img.height,
            "source": source,
            "lighting": lighting,
            "background": background,
            "is_multi": False,
            "status": "unlabeled",
            "uploaded_by": admin,
            "uploaded_at": _now(),
            "schema_version": 1,
        }
        _db().collection("images").document(image_id).set(doc)
        created.append({k: doc[k] for k in ("image_id", "gcs_path", "width", "height")})

    # bump batch image_count atomically
    from google.cloud import firestore

    batch_ref.update({"image_count": firestore.Increment(len(created))})
    return {"uploaded": len(created), "images": created}


@router.get("/queue")
def queue(
    batch_id: Optional[str] = None,
    status: str = "unlabeled",
    admin: str = Depends(require_admin),
) -> dict:
    """List images by status (default unlabeled), optionally filtered by batch."""
    from google.cloud.firestore_v1.base_query import FieldFilter

    q = _db().collection("images").where(filter=FieldFilter("status", "==", status))
    if batch_id:
        q = q.where(filter=FieldFilter("batch_id", "==", batch_id))
    items = []
    for snap in q.stream():
        d = snap.to_dict()
        items.append({
            "image_id": d.get("image_id"),
            "gcs_path": d.get("gcs_path"),
            "batch_id": d.get("batch_id"),
            "sample_tag": d.get("sample_tag"),
            "is_multi": d.get("is_multi", False),
            "status": d.get("status"),
        })
    return {"count": len(items), "images": items}
