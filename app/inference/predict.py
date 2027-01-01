"""Run inference on one or more PIL images and produce aggregated output."""
import torch

from app.inference.postprocess import aggregate_raw_levels, build_response
from app.inference.transforms import prepare_tensor
from app.model import get_model

# Minimum detection confidence to consider an image a valid avocado detection.
# Below this, the frame is treated as "no avocado" rather than forcing a guess.
# Lowered from 0.5 to catch avocados that are off-center / less "studio-like".
# Re-tested against non-avocados to confirm rejection still holds.
DETECTION_CONFIDENCE_THRESHOLD = 0.4
# Below this best-confidence, we ask the user for another angle rather than asserting.
UNSURE_CONFIDENCE_THRESHOLD = 0.55


def _process_output(probas, pred_boxes, pred_attrs, image_size):
    """Turn one image's raw tensors into a response dict (or no-detection)."""
    selected_index = _select_avocado_index(probas, pred_boxes)
    if selected_index is None:
        return {"category": None, "confidence": 0.0, "box": None, "_raw_level": None}
    return build_response(probas, pred_boxes, pred_attrs, selected_index, image_size)


def _run_batch(pil_images):
    """Run ALL images through the model in ONE forward pass (batched)."""
    model = get_model()
    device = next(model.parameters()).device

    tensors = [prepare_tensor(img) for img in pil_images]   # each [1,3,640,640]
    batch = torch.cat(tensors, dim=0).to(device)            # [N,3,640,640]

    with torch.no_grad():
        outputs = model(batch)

    results = []
    for i, img in enumerate(pil_images):
        pred_logits = outputs["pred_logits"][i].cpu()
        pred_boxes = outputs["pred_boxes"][i].cpu()
        pred_attrs = outputs["pred_attributes"][i].cpu()
        probas = _select_probas(pred_logits)
        results.append(_process_output(probas, pred_boxes, pred_attrs, img.size))
    return results


def predict_image(pil_img) -> dict:
    """Single-image convenience wrapper."""
    return _run_batch([pil_img])[0]


def predict_images(pil_images: list, allow_single: bool = False) -> dict:
    """Aggregate predictions across multiple images of the same avocado.

    Runs ALL images in one batched forward pass, keeps those with a plausible
    detection, and combines ripeness by median. The numeric scale is used only
    internally for aggregation and NEVER returned to the client.
    """
    per_image = _run_batch(pil_images)

    raw_levels = []
    valid = []
    for res in per_image:
        if res.get("_raw_level") is None or res.get("confidence", 0) < DETECTION_CONFIDENCE_THRESHOLD:
            continue
        raw_levels.append(res["_raw_level"])
        valid.append(res)

    if not raw_levels:
        return {
            "category": None,
            "confidence": 0.0,
            "box": None,
            "images_used": 0,
            "needs_another_angle": True,
            "reason": "no_avocado",
        }

    aggregated = aggregate_raw_levels(raw_levels)
    representative = min(valid, key=lambda r: abs(r["_raw_level"] - aggregated))

    # "Needs another angle" when the best per-image confidence is low. For the public
    # flow we ALSO require >=2 valid images (nudge users to take multiple angles); the
    # admin single-photo path sets allow_single=True to bypass that requirement.
    best_conf = max(r["confidence"] for r in valid)
    needs_angle = best_conf < UNSURE_CONFIDENCE_THRESHOLD or (not allow_single and len(valid) < 2)

    return {
        "category": representative["category"],
        "confidence": round(best_conf, 2),
        "box": representative["box"],
        "images_used": len(valid),
        "needs_another_angle": needs_angle,
    }


def _select_probas(pred_logits: torch.Tensor) -> torch.Tensor:
    probas_0 = pred_logits.sigmoid()[:, 0]
    if pred_logits.shape[1] > 1:
        probas_1 = pred_logits.sigmoid()[:, 1]
        return probas_1 if probas_1.max() > probas_0.max() else probas_0
    return probas_0


def _select_avocado_index(
    probas: torch.Tensor,
    pred_boxes: torch.Tensor,
    confidence_threshold: float = DETECTION_CONFIDENCE_THRESHOLD,
):
    """Pick the most plausible avocado detection, or None if none is plausible.

    Combines two rejection signals so arbitrary objects are not reported as avocados:
    1. Confidence: a query must score above `confidence_threshold`.
    2. Geometry: the predicted box must look like an avocado, not a full-frame/
       extreme-aspect object (e.g. a face filling the frame).
    """
    widths = pred_boxes[:, 2].clamp(min=0.0, max=1.0)
    heights = pred_boxes[:, 3].clamp(min=0.0, max=1.0)
    areas = widths * heights

    plausible = (
        (probas >= confidence_threshold)
        & (areas >= 0.02)
        & (areas <= 0.85)
        & (widths <= 0.92)
        & (heights <= 0.92)
    )

    if not plausible.any():
        # Relaxed fallback: allow lower confidence only if the geometry is still
        # avocado-like (still rejects full-frame/edge detections).
        fallback = (probas >= 0.25) & (areas >= 0.02) & (areas <= 0.85)
        plausible = fallback if fallback.any() else torch.zeros_like(plausible)

    if not plausible.any():
        return None

    candidate_indexes = torch.where(plausible)[0]
    candidate_boxes = pred_boxes[candidate_indexes]
    candidate_scores = probas[candidate_indexes]
    candidate_areas = areas[candidate_indexes]
    center_distance = torch.sqrt(
        (candidate_boxes[:, 0] - 0.5) ** 2 + (candidate_boxes[:, 1] - 0.5) ** 2
    )

    # Only a very slight center preference (was 0.18, which over-penalized real,
    # off-center supermarket shots). Confidence dominates; area still discouraged.
    ranking_scores = candidate_scores - (0.05 * center_distance) - (0.10 * candidate_areas)
    best_local_index = torch.argmax(ranking_scores).item()
    return int(candidate_indexes[best_local_index].item())
