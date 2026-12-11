"""Run inference on one or more PIL images and produce aggregated output."""
import torch

from app.inference.postprocess import aggregate_raw_levels, build_response
from app.inference.transforms import prepare_tensor
from app.model import get_model

# Minimum detection confidence to consider an image a valid avocado detection.
# Below this, the frame is treated as "no avocado" rather than forcing a guess.
DETECTION_CONFIDENCE_THRESHOLD = 0.5


def _process_output(probas, pred_boxes, pred_attrs, image_size):
    """Turn one image's raw tensors into a response dict (or no-detection)."""
    selected_index = _select_avocado_index(probas, pred_boxes)
    if selected_index is None:
        return {"ripeness": None, "confidence": 0.0, "advice": None,
                "raw_level": None, "selected_attr": 0.0, "max_attr": 0.0,
                "box": None}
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


def predict_images(pil_images: list) -> dict:
    """Aggregate predictions across multiple images of the same avocado.

    Runs ALL images in one batched forward pass (much faster than one-by-one),
    keeps those with a plausible detection, and combines ripeness by median.
    """
    per_image = _run_batch(pil_images)

    raw_levels = []
    per_image_results = []
    for res in per_image:
        if res.get("raw_level") is None or res.get("confidence", 0) < DETECTION_CONFIDENCE_THRESHOLD:
            continue
        raw_levels.append(res["raw_level"])
        per_image_results.append(res)

    if not raw_levels:
        return {
            "ripeness": None,
            "confidence": 0.0,
            "advice": "No avocado detected in any photo. Please retake with clearer images.",
            "raw_level": None,
            "selected_attr": 0.0,
            "max_attr": 0.0,
            "box": None,
            "images_used": 0,
            "per_image": per_image_results,
        }

    aggregated = aggregate_raw_levels(raw_levels)
    # Reuse the confidence/box from the image closest to the median (most representative).
    representative = min(per_image_results, key=lambda r: abs(r["raw_level"] - aggregated))

    return {
        "ripeness": representative["ripeness"],
        "confidence": representative["confidence"],
        "advice": representative["advice"],
        "raw_level": round(aggregated, 2),
        "selected_attr": representative["selected_attr"],
        "max_attr": representative["max_attr"],
        "box": representative["box"],
        "images_used": len(raw_levels),
        "per_image": per_image_results,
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
        fallback = (probas >= 0.3) & (areas >= 0.02) & (areas <= 0.85)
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

    # Prefer detections that are closer to center and not excessive area.
    ranking_scores = candidate_scores - (0.18 * center_distance) - (0.12 * candidate_areas)
    best_local_index = torch.argmax(ranking_scores).item()
    return int(candidate_indexes[best_local_index].item())
