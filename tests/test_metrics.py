import numpy as np

from vfm.metrics import REF_DRY, REF_FLOODED, REF_OUT, REF_TRACE, confusion, px_to_ha, scores


def test_confusion_counts_whole_pixels_and_skips_unscored():
    ref = np.array([REF_FLOODED, REF_FLOODED, REF_DRY, REF_TRACE, REF_OUT, REF_FLOODED])
    det = np.array([True, False, True, True, True, True])
    dom = np.array([True, True, True, True, True, False])
    c = confusion(det, ref, dom)
    assert c == {"domain_px": 4, "ref_px": 2, "detected_px": 3, "tp": 1, "fp": 2, "fn": 1, "trace_px": 1, "trace_detected": 1}
    s = scores(c)
    assert s["recall"] == 0.5
    assert np.isclose(s["precision"], 1 / 3)
    assert s["fp_in_trace_share"] == 0.5


def test_scores_undefined_without_positives():
    s = scores({"tp": 0, "fp": 0, "fn": 0, "trace_detected": 0})
    assert s == {"recall": None, "precision": None, "fp_in_trace_share": None}


def test_px_to_ha():
    assert px_to_ha(100, 10) == 1.0
