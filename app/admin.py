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
from fastapi.responses import Response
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
        "is_test": bool(payload.get("is_test", False)),
        "image_count": 0,
        "created_at": _now(),
        "schema_version": 1,
    }
    _db().collection("batches").document(batch_id).set(doc)
    return {"batch_id": batch_id, "created_at": doc["created_at"]}


@router.get("/batches")
def list_batches(admin: str = Depends(require_admin)) -> dict:
    """List batches (newest first)."""
    items = []
    for snap in _db().collection("batches").stream():
        d = snap.to_dict()
        items.append({
            "batch_id": d.get("batch_id"),
            "label": d.get("label"),
            "is_test": d.get("is_test", False),
            "image_count": d.get("image_count", 0),
            "created_at": d.get("created_at"),
        })
    items.sort(key=lambda x: x.get("created_at") or "", reverse=True)
    return {"count": len(items), "batches": items}


@router.put("/batches/{batch_id}")
def update_batch(batch_id: str, payload: dict, admin: str = Depends(require_admin)) -> dict:
    """Update batch fields (currently is_test, label, notes). Body: partial fields."""
    ref = _db().collection("batches").document(batch_id)
    if not ref.get().exists:
        raise HTTPException(status_code=404, detail="Batch not found")
    upd = {}
    if "is_test" in (payload or {}):
        upd["is_test"] = bool(payload["is_test"])
    if "label" in (payload or {}):
        upd["label"] = payload["label"]
    if "notes" in (payload or {}):
        upd["notes"] = payload["notes"]
    if not upd:
        raise HTTPException(status_code=400, detail="No updatable fields provided")
    ref.update(upd)
    return {"batch_id": batch_id, **upd}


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


# ── Labels (multi-avocado + evidence) ────────────────────────────────────────

_VALID_STAGES = {1, 2, 3, 4, 5}
_VALID_DAMAGE = {"none", "bruise", "cut", "brown", "mold"}


def _validate_box(box, w, h, where: str):
    """Validate a pixel box {x,y,w,h} within image bounds. Returns normalized later."""
    if not isinstance(box, dict):
        raise HTTPException(status_code=400, detail=f"{where}: box required")
    try:
        x, y, bw, bh = float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"])
    except (KeyError, TypeError, ValueError):
        raise HTTPException(status_code=400, detail=f"{where}: box needs x,y,w,h")
    if bw <= 0 or bh <= 0:
        raise HTTPException(status_code=400, detail=f"{where}: box w/h must be > 0")
    # clamp to image bounds (don't reject slightly-out-of-bounds drags)
    x = max(0, min(x, w - 1)); y = max(0, min(y, h - 1))
    bw = min(bw, w - x); bh = min(bh, h - y)
    return {"x": round(x), "y": round(y), "w": round(bw), "h": round(bh)}


def _norm_box(box, w, h):
    return {"x": box["x"]/w, "y": box["y"]/h, "w": box["w"]/w, "h": box["h"]/h}


@router.get("/images/{image_id}")
def get_image(image_id: str, admin: str = Depends(require_admin)) -> dict:
    """Return image doc + existing label (if any). Image BYTES are served via
    GET /admin/image/{image_id} (proxy), not a signed URL."""
    img_ref = _db().collection("images").document(image_id)
    snap = img_ref.get()
    if not snap.exists:
        raise HTTPException(status_code=404, detail="Image not found")
    d = snap.to_dict()
    label_snap = _db().collection("labels").document(image_id).get()
    return {
        "image": d,
        "label": label_snap.to_dict() if label_snap.exists else None,
    }


@router.get("/image/{image_id}")
def get_image_bytes(image_id: str, admin: str = Depends(require_admin)) -> Response:
    """Stream the raw image bytes (admin-only). Used by the labeling UI; avoids
    GCS signed-URL permission complexity on Cloud Run."""
    snap = _db().collection("images").document(image_id).get()
    if not snap.exists:
        raise HTTPException(status_code=404, detail="Image not found")
    d = snap.to_dict()
    blob = _gcs().bucket(config.IMAGES_BUCKET).blob(d["gcs_path"])
    try:
        data = blob.download_as_bytes()
    except Exception:
        raise HTTPException(status_code=404, detail="Image object not found")
    return Response(content=data, media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=300"})


@router.put("/labels/{image_id}")
def put_label(image_id: str, payload: dict, admin: str = Depends(require_admin)) -> dict:
    """Upsert a full label doc for an image. Supports multi-avocado via objects[].

    Body:
    { "objects": [ { sample_tag?, box{x,y,w,h}, stage 1-5, damage?, notes?,
                     label_confidence?, partial?, features?{...},
                     evidence?: [{box{x,y,w,h}, note}] } ],
      "approved": bool }
    """
    img_snap = _db().collection("images").document(image_id).get()
    if not img_snap.exists:
        raise HTTPException(status_code=404, detail="Image not found")
    img = img_snap.to_dict()
    w, h = int(img.get("width") or 1), int(img.get("height") or 1)
    is_multi = bool(img.get("is_multi"))

    objects_in = (payload or {}).get("objects")
    if not isinstance(objects_in, list) or len(objects_in) == 0:
        raise HTTPException(status_code=400, detail="objects[] required (>=1)")

    cleaned = []
    for i, obj in enumerate(objects_in):
        where = f"objects[{i}]"
        stage = obj.get("stage")
        if stage not in _VALID_STAGES:
            raise HTTPException(status_code=400, detail=f"{where}: stage must be 1-5")
        # box required for multi-avocado; optional single
        box = None
        if obj.get("box") is not None:
            box = _validate_box(obj["box"], w, h, where)
        elif is_multi:
            raise HTTPException(status_code=400, detail=f"{where}: box required for multi-avocado image")

        damage = obj.get("damage", "none")
        if damage not in _VALID_DAMAGE:
            raise HTTPException(status_code=400, detail=f"{where}: invalid damage")

        features = obj.get("features") or {}
        if not isinstance(features, dict):
            raise HTTPException(status_code=400, detail=f"{where}: features must be object")

        evidence_clean = []
        for j, ev in enumerate(obj.get("evidence") or []):
            evbox = _validate_box(ev.get("box"), w, h, f"{where}.evidence[{j}]")
            evidence_clean.append({"box": _norm_box(evbox, w, h), "note": (ev.get("note") or "")[:300]})

        cleaned.append({
            "sample_tag": obj.get("sample_tag"),
            "box": _norm_box(box, w, h) if box else None,
            "stage": stage,
            "damage": damage,
            "notes": (obj.get("notes") or "")[:500],
            "label_confidence": obj.get("label_confidence", "certain"),
            "partial": bool(obj.get("partial", False)),
            "features": features,
            "evidence": evidence_clean,
        })

    doc = {
        "image_id": image_id,
        "batch_id": img.get("batch_id"),
        "objects": cleaned,
        "approved": bool((payload or {}).get("approved", False)),
        "labeler": admin,
        "updated_at": _now(),
        "schema_version": 1,
    }
    _db().collection("labels").document(image_id).set(doc, merge=True)
    # mark image labeled
    _db().collection("images").document(image_id).update({"status": "labeled"})
    return {"image_id": image_id, "objects": len(cleaned), "approved": doc["approved"]}


@router.post("/labels/{image_id}/approve")
def approve_label(image_id: str, payload: dict, admin: str = Depends(require_admin)) -> dict:
    """Approve or reject a label. Body: {approved: true} OR {excluded_reason: 'blurry'}"""
    ref = _db().collection("labels").document(image_id)
    if not ref.get().exists:
        raise HTTPException(status_code=404, detail="Label not found")
    approved = bool((payload or {}).get("approved", False))
    reason = (payload or {}).get("excluded_reason")
    upd = {"approved": approved, "reviewer": admin, "reviewed_at": _now()}
    if reason:
        upd["excluded_reason"] = reason
        upd["approved"] = False
    ref.update(upd)
    status = "labeled" if approved else ("rejected" if reason else "labeled")
    _db().collection("images").document(image_id).update({"status": status})
    return {"image_id": image_id, "approved": approved, "excluded_reason": reason}


@router.get("/samples/{sample_tag}")
def get_sample(sample_tag: str, admin: str = Depends(require_admin)) -> dict:
    """Return all images for a sample tag + the last known stage (cross-day reminder)."""
    from google.cloud.firestore_v1.base_query import FieldFilter
    imgs = []
    for snap in _db().collection("images").where(filter=FieldFilter("sample_tag", "==", sample_tag)).stream():
        imgs.append(snap.to_dict())
    last_stage = None
    last_labeled_at = None
    # find latest label among these images
    for im in imgs:
        ls = _db().collection("labels").document(im["image_id"]).get()
        if ls.exists:
            lab = ls.to_dict()
            if lab.get("objects"):
                st = lab["objects"][0].get("stage")
                t = lab.get("updated_at")
                if t and (last_labeled_at is None or t > last_labeled_at):
                    last_labeled_at = t; last_stage = st
    return {
        "sample_tag": sample_tag,
        "last_stage": last_stage,
        "last_labeled_at": last_labeled_at,
        "images": [{"image_id": i["image_id"], "status": i.get("status")} for i in imgs],
    }


# ── Dataset export -> Roboflow COCO (approved labels only) ───────────────────

import json as _json
import random as _random


@router.post("/export")
def export_dataset(payload: dict, admin: str = Depends(require_admin)) -> dict:
    """Build a frozen Roboflow-COCO dataset version from APPROVED labels.

    Body: { name:"dataset-vN", split:{train,valid,test}, seed:int }
    Produces GCS: exports/<version>/<split>/{_annotations.coco.json, <images>}
    Each approved object -> one COCO annotation: bbox + attributes.ripeness_id.
    """
    from google.cloud.firestore_v1.base_query import FieldFilter

    name = (payload or {}).get("name") or ("dataset-" + uuid.uuid4().hex[:6])
    split = (payload or {}).get("split") or {"train": 0.8, "valid": 0.1, "test": 0.1}
    seed = int((payload or {}).get("seed", 42))

    # gather approved labels
    approved = []
    for snap in _db().collection("labels").where(filter=FieldFilter("approved", "==", True)).stream():
        approved.append(snap.to_dict())
    if not approved:
        raise HTTPException(status_code=400, detail="No approved labels to export")

    # load image docs
    image_ids = [lab["image_id"] for lab in approved]
    imgdocs = {}
    for iid in image_ids:
        s = _db().collection("images").document(iid).get()
        if s.exists:
            imgdocs[iid] = s.to_dict()

    # EXCLUDE test batches from training export
    test_batch_cache = {}
    def _is_test_batch(bid):
        if bid not in test_batch_cache:
            bs = _db().collection("batches").document(bid).get() if bid else None
            test_batch_cache[bid] = bool(bs.get("is_test")) if (bs and bs.exists) else False
        return test_batch_cache[bid]

    approved = [
        lab for lab in approved
        if not _is_test_batch((imgdocs.get(lab["image_id"]) or {}).get("batch_id"))
    ]
    if not approved:
        raise HTTPException(status_code=400, detail="No approved labels to export (after excluding test batches)")

    # deterministic split
    _random.seed(seed)
    _random.shuffle(approved)
    n = len(approved)
    n_train = int(n * split["train"]); n_valid = int(n * split["valid"])
    splits = {
        "train": approved[:n_train],
        "valid": approved[n_train:n_train + n_valid],
        "test": approved[n_train + n_valid:],
    }

    bucket = _gcs().bucket(config.IMAGES_BUCKET)
    version = name
    counts = {}
    for split_name, labs in splits.items():
        images_out, annotations_out = [], []
        ann_id = 1; img_id = 1
        for lab in labs:
            img = imgdocs.get(lab["image_id"])
            if not img:
                continue
            w, h = int(img["width"]), int(img["height"])
            images_out.append({
                "id": img_id, "file_name": f"{lab['image_id']}.jpg",
                "width": w, "height": h,
            })
            for obj in lab.get("objects", []):
                box = obj.get("box")
                if not box:
                    continue  # skip box-less (can't annotate)
                # COCO bbox = [x,y,w,h] in pixels
                x = box["x"] * w; y = box["y"] * h; bw = box["w"] * w; bh = box["h"] * h
                annotations_out.append({
                    "id": ann_id, "image_id": img_id, "category_id": 1,
                    "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2), "iscrowd": 0,
                    "attributes": {"ripeness_id": int(obj["stage"])},
                })
                ann_id += 1
            # copy image bytes into export prefix
            src = bucket.blob(img["gcs_path"])
            dst = bucket.blob(f"exports/{version}/{split_name}/{lab['image_id']}.jpg")
            if src.exists():
                bucket.copy_blob(src, bucket, dst.name)
            img_id += 1

        coco = {
            "info": {"description": f"avocado {version}"},
            "licenses": [],
            "images": images_out,
            "annotations": annotations_out,
            "categories": [{"id": 1, "name": "avocado", "supercategory": "none"}],
        }
        blob = bucket.blob(f"exports/{version}/{split_name}/_annotations.coco.json")
        blob.upload_from_string(_json.dumps(coco), content_type="application/json")
        counts[split_name] = {"images": len(images_out), "annotations": len(annotations_out)}

    meta = {
        "dataset_version": version,
        "gcs_prefix": f"exports/{version}",
        "counts": counts,
        "split": split, "seed": seed, "labeler": admin,
        "created_at": _now(), "frozen": True, "schema_version": 1,
    }
    _db().collection("exports").document(version).set(meta)
    return meta


@router.get("/export/{version}")
def get_export(version: str, admin: str = Depends(require_admin)) -> dict:
    s = _db().collection("exports").document(version).get()
    if not s.exists:
        raise HTTPException(status_code=404, detail="Export not found")
    return s.to_dict()


# ── Admin inference (single photo allowed; no daily credits) ─────────────────

@router.post("/infer")
async def admin_infer(
    file: UploadFile = File(...),
    admin: str = Depends(require_admin),
) -> dict:
    """Run inference on ONE image for the admin. Unlike public /predict this allows a
    single confident photo (allow_single=True) and does NOT consume daily credits."""
    from app.inference import predict_images

    img = _validate_and_clean(file)
    result = predict_images([img], allow_single=True)
    return result
