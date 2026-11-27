"""Agreement between a detected flood map and a reference, counted in whole pixels."""

from __future__ import annotations

import numpy as np

REF_DRY, REF_FLOODED, REF_TRACE, REF_OUT = 0, 1, 2, 255


def confusion(detected: np.ndarray, reference: np.ndarray, domain: np.ndarray) -> dict[str, int]:
    """Pixel counts inside `domain` (bool). The reference is 0 dry, 1 flooded, 2 flood trace, 255 not scored.

    Positives are reference 'flooded' pixels. Flood-trace pixels count as reference negatives for
    precision, and detections inside them are also counted on their own (trace_detected).
    """
    d = domain & (reference != REF_OUT)
    det = detected & d
    ref = (reference == REF_FLOODED) & d
    trace = (reference == REF_TRACE) & d
    return {
        "domain_px": int(d.sum()),
        "ref_px": int(ref.sum()),
        "detected_px": int(det.sum()),
        "tp": int((det & ref).sum()),
        "fp": int((det & ~ref).sum()),
        "fn": int((~det & ref).sum()),
        "trace_px": int(trace.sum()),
        "trace_detected": int((det & trace).sum()),
    }


def scores(c: dict[str, int]) -> dict[str, float | None]:
    """Recall and precision (None when undefined), and the share of false positives that lie in flood traces."""
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    return {
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "fp_in_trace_share": c["trace_detected"] / fp if fp else None,
    }


def px_to_ha(px: int, cell_m: float) -> float:
    return px * cell_m * cell_m / 10_000
