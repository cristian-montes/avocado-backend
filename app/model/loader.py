"""RF-DETR model loading with integrity verification.

The fine-tuned weights and the base pretrain both live in GCS and are downloaded
to /tmp at runtime (NOT baked into the container image). This keeps the image small.

Why the base pretrain is needed at all: RFDETRSmall() constructs the architecture
and loads "rf-detr-small.pth" before we overwrite it with our fine-tuned state_dict.
By passing an absolute local path as pretrain_weights, the fork skips its own
download (which would otherwise try to write to the non-writable CWD /app).
"""
import hashlib
import hmac
import logging
import os
import threading
from pathlib import Path

import torch

from app import config

logger = logging.getLogger(__name__)

# Version the local weight path by the expected SHA so a stale file from a previous
# deploy (same instance, reused /tmp) can never be picked up under a new SHA.
def _versioned_weights_path() -> Path:
    base = Path(config.MODEL_PATH)
    sha = (config.MODEL_SHA256 or "unknown")[:16]
    return base.with_name(f"{base.stem}-{sha}{base.suffix}")


_weights_filename = str(_versioned_weights_path())
pytorch_model = None
model_load_error = None
model_lock = threading.Lock()


def _download_gcs(uri: str, destination: Path, expected_sha256: str | None = None) -> None:
    """Download a gs:// object to a local path atomically.

    If the file already exists AND expected_sha256 is given, verify it; if the hash
    does not match (stale/corrupt), re-download. This prevents the classic
    "warm instance reuses old /tmp file" mismatch.
    """
    # Fast path: a valid local file already present (verified if we have a hash).
    if os.path.exists(destination):
        if expected_sha256 is None:
            return
        if hmac.compare_digest(sha256_file(str(destination)), expected_sha256.lower()):
            return
        logger.warning("Existing %s failed hash check; re-downloading", destination.name)

    if not uri or not uri.startswith("gs://"):
        raise RuntimeError(f"Expected a gs:// URI, got: {uri!r}")

    bucket_name, object_name = uri[5:].split("/", 1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".download")

    try:
        from google.cloud import storage

        client = storage.Client()
        blob = client.bucket(bucket_name).blob(object_name)
        blob.download_to_filename(str(temporary_path))
        os.replace(temporary_path, destination)
        logger.info(
            "Downloaded %s from Cloud Storage (size=%s sha256=%s)",
            destination.name, os.path.getsize(destination), sha256_file(str(destination)),
        )
    except Exception:
        temporary_path.unlink(missing_ok=True)
        logger.exception("Model artifact download failed: %s", destination.name)
        raise


def ensure_model_available() -> None:
    _download_gcs(config.MODEL_GCS_URI, Path(_weights_filename), expected_sha256=config.MODEL_SHA256)


def _ensure_base_pretrain_available() -> Path:
    """Download the base RF-DETR pretrain into a writable dir and return its path.

    Versioned by SHA (when MODEL_BASE_SHA256 is set) and hash-verified, so a
    tampered or stale base file is rejected re-downloaded before torch.load runs.
    """
    base_sha = (config.MODEL_BASE_SHA256 or "").lower() or None
    name = config.MODEL_BASE_FILENAME
    if base_sha:
        p = Path(name)
        name = f"{p.stem}-{base_sha[:16]}{p.suffix}"
    base_path = Path(config.RFDETR_DOWNLOAD_DIR) / name
    _download_gcs(config.MODEL_BASE_GCS_URI, base_path, expected_sha256=base_sha)
    return base_path


def sha256_file(path: str) -> str:
    model_hash = hashlib.sha256()
    with open(path, "rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            model_hash.update(chunk)
    return model_hash.hexdigest()


def get_model():
    """Load (once, lazily) and return the inference model."""
    global pytorch_model, model_load_error

    if pytorch_model is not None:
        return pytorch_model

    with model_lock:
        if pytorch_model is not None:
            return pytorch_model

        try:
            ensure_model_available()
            base_pretrain_path = _ensure_base_pretrain_available()

            if not config.MODEL_SHA256:
                raise RuntimeError("MODEL_SHA256 is not configured")

            if not hmac.compare_digest(sha256_file(_weights_filename), config.MODEL_SHA256.lower()):
                actual = sha256_file(_weights_filename)
                logger.error(
                    "Hash mismatch: file=%s expected=%s actual=%s path=%s size=%s",
                    _weights_filename, config.MODEL_SHA256.lower(), actual,
                    _weights_filename, os.path.getsize(_weights_filename),
                )
                raise RuntimeError("Model artifact hash does not match MODEL_SHA256")

            try:
                from rfdetr import RFDETRSmall
            except ImportError:
                import traceback

                print("RF-DETR import failed:")
                print(traceback.format_exc())
                raise

            # Pass an absolute pretrain path so the fork loads it directly and
            # skips its own download (which writes to non-writable CWD).
            base_model = RFDETRSmall(
                resolution=640,
                num_classes=1,
                num_attributes=1,
                pretrain_weights=str(base_pretrain_path),
                download_dir=config.RFDETR_DOWNLOAD_DIR,
            )

            checkpoint = torch.load(
                _weights_filename,
                map_location=torch.device("cpu"),
                weights_only=True,
            )
            if isinstance(checkpoint, dict) and "model" in checkpoint:
                state_dict = checkpoint["model"]
            else:
                state_dict = checkpoint

            base_model.model.model.load_state_dict(state_dict)
            loaded_model = base_model.model.model
            loaded_model.eval()

            pytorch_model = loaded_model
            model_load_error = None
            logger.info("RFDETRSmall weights loaded successfully")
            return pytorch_model
        except Exception as e:
            import traceback

            model_load_error = traceback.format_exc()
            logger.exception("Model loading failed")
            raise


def model_is_loaded() -> bool:
    return pytorch_model is not None
