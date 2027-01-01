"""Post-processing: map raw model outputs to a ripeness prediction."""
import statistics

import torch


def cxcywh_to_xyxy(box: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = box.unbind(-1)
    return torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), dim=-1)


def normalized_box_to_pixels(box: torch.Tensor, image_width: int, image_height: int) -> dict:
    x0, y0, x1, y1 = cxcywh_to_xyxy(box).clamp(0.0, 1.0).tolist()
    return {
        "x": round(x0 * image_width),
        "y": round(y0 * image_height),
        "width": round((x1 - x0) * image_width),
        "height": round((y1 - y0) * image_height),
    }


def build_response(
    probas: torch.Tensor,
    pred_boxes: torch.Tensor,
    pred_attrs: torch.Tensor,
    selected_index: int,
    image_size: tuple[int, int],
) -> dict:
    """Turn selected raw outputs into the API response dict."""
    selected_box = pred_boxes[selected_index]
    selected_attr = float(pred_attrs[selected_index, 0])
    final_confidence = float(probas[selected_index])

    pooled_attr = max(0.0, min(1.0, selected_attr))
    ripeness_score = (pooled_attr * 4.0) + 1.0
    avocado_box = normalized_box_to_pixels(selected_box, *image_size)

    # Collapse the internal 1-5 scale into 3 user-facing categories. The numeric
    # score/stage is NEVER returned to clients (protects the model from probing /
    # distillation). Calibrated boundaries: Ripe = stage 3 = [2.80, 3.80).
    category = _category_for(ripeness_score)

    return {
        "category": category,
        "confidence": round(final_confidence, 2),
        "box": avocado_box,
        # internal-only fields (stripped before leaving the API; used for aggregation)
        "_raw_level": ripeness_score,
    }


def _category_for(ripeness_score: float) -> str:
    # Grouping per product definition:
    #   underripe = stages 1-2, ripe = stages 3-4, overripe = stage 5.
    # Boundaries are midpoints between calibrated stage averages
    # (s2~2.03, s3~3.56, s4~4.03, s5~4.48).
    if ripeness_score < 2.80:
        return "underripe"   # stages 1-2
    if ripeness_score < 4.25:
        return "ripe"        # stages 3-4  (boundary between s4 and s5)
    return "overripe"        # stage 5


def aggregate_raw_levels(raw_levels: list[float]) -> float:
    """Combine per-image ripeness scores using the median.

    Median resists a single bad angle/photo skewing the result, unlike a mean.
    """
    if not raw_levels:
        raise ValueError("No detections to aggregate")
    return statistics.median(raw_levels)
