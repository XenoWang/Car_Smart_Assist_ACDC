"""Hand-enumerated native boxes and scores for response and localization diagnostics."""

import json

import numpy as np
import pytest
from _response_spatial import diagnose


GT = [0, 0, 10, 10]


def frame(boxes, sparse, *, targets=((6, GT),), final=(), owners=()):
    n = len(boxes)
    return dict(
        targets=[dict(raw_id=i, class_id=c, box=b) for i, (c, b) in enumerate(targets)],
        boxes=np.asarray(boxes, dtype=np.float64).reshape(n, 4),
        scores=np.asarray([[s.get(i, 0) for i in range(9)] for s in sparse],
                          dtype=np.float32).reshape(n, 9),
        xy=np.array([[i, 4] for i in range(n)], dtype=float).reshape(n, 2),
        strides=np.full(n, 16), thresholds=[0.5] * 9, final=final, owners=owners,
    )


def test_weak_uses_all_qualified_channels_and_the_local_true_peak():
    # Exactly half and 30% of the GT area. The second anchor has a strong
    # response for another category but never meets the geometry requirement.
    f = frame([[0, 0, 5, 10], [0, 0, 3, 10], [24, 24, 40, 40]],
              [{6: 0.002, 5: 0.009}, {6: 0.008, 3: 0.4}, {6: 1.0}])
    t = diagnose(**f)[0]
    assert t["weak"] and not t["strict_weak"] and not t["shift"]
    assert t["geometry_count"] == 1 and t["geometry_max"] == pytest.approx(0.009)
    assert t["geometry_true"] == pytest.approx(0.002)
    assert t["sensitivity"]["0.3"]["peak"]["anchor"] == 1
    assert t["sensitivity"]["0.4"]["strict_weak"]
    f["scores"][1, 6] = 0.01
    assert not diagnose(**f)[0]["weak"]
    f["scores"][1, 6] = 0
    f["scores"][0, 8] = 0.01
    assert not diagnose(**f)[0]["weak"]


def test_shift_needs_a_winning_peak_and_separate_positions_on_the_same_target():
    # Anchor 1 has the highest true score but loses to class 8. Anchor 2
    # passes by FP32 equality, despite a smaller true score. Anchor 3 is
    # geometrically valid but poorly classified. Anchor 4 is at IoU 0.1.
    f = frame([GT, [0, 0, 4, 10], [0, 0, 3, 10], [0, 0, 5, 10], [0, 0, 1, 10]],
              [{6: 0.2}, {8: 0.95, 6: 0.9}, {6: 0.7}, {6: 0.3}, {6: 0.8}])
    f["thresholds"][6] = 0.7
    f["xy"] = [[0, 0], [4, 8], [6, 8], [3, 4], [7, 4]]
    f["strides"] = [32, 8, 16, 16, 8]
    t = diagnose(**f)[0]
    json.dumps(t, allow_nan=False)
    assert t["shift"] and not t["geometry_pass"] and not t["weak"]
    assert t["sensitivity"]["0.1"]["shift_witness"]["anchor"] == 4
    assert not t["sensitivity"]["0.4"]["shift"]
    point = t["sensitivity"]["0.3"]["shift_witness"]
    assert (point["anchor"], point["stride"], point["nearest_geometry"]) == (2, 16, 3)
    assert point["distance_best"] == pytest.approx(1)
    assert point["distance_geometry"] == pytest.approx(0.5)
    assert t["levels"]["16"] == dict(best=3, center=3, local=2)
    assert t["levels"]["8"] == dict(best=1, center=4, local=1)
    assert t["level_peaks"]["8"]["winner"] == 8
    assert t["best"]["anchor"] == 0
    # A qualifying true score blocks shift even if it loses the class contest.
    f["scores"][3, 6], f["scores"][3, 0] = 0.75, 0.8
    t = diagnose(**f)[0]
    assert t["geometry_pass"] and not t["shift"]


def test_unique_local_owner_ties_and_foreign_same_class_are_excluded():
    # GTs [0,10] and [4,14]. The middle rectangle has IoU 6/10 with
    # both. The right rectangle has IoU 4/10 with GT0 but 1 with GT1.
    f = frame([GT, [4, 0, 10, 10], [4, 0, 14, 10]],
              [{6: 0.001}, {6: 0.9}, {6: 0.95}],
              targets=((6, GT), (6, [4, 0, 14, 10]), (5, GT)))
    out = diagnose(**f)
    assert set(out) == {0, 1}
    for i, peak in ((0, 0), (1, 2)):
        main = out[i]["sensitivity"]["0.3"]
        assert (main["local_count"], main["excluded_same"], main["tied_same"]) == (1, 2, 1)
        assert main["peak"]["anchor"] == peak
    assert not out[0]["shift"]
    # The strong tied point is still part of the *full* geometry set.
    assert not out[0]["weak"] and out[0]["geometry_count"] == 2


def test_mixed_shift_and_confusion_use_distinct_evidence_and_deduplicate():
    # Two wrong-class detections can cover the same GT. Keep the first
    # qualifying detection by actual confidence order, not anchor index.
    f = frame([GT, [0, 0, 4, 10], GT], [{5: 0.7}, {3: 0.6}, {8: 0.9}],
              targets=((3, GT),), final=[2, 0, 1], owners=[None, None, None])
    t = diagnose(**f)[0]
    assert t["shift"] and t["confusion"] and t["loose_confusion"]
    assert [w["reason"] for w in t["wrong_final"]] == [None, "duplicate"]
    assert t["confusion_witness"]["anchor"] == 2
    assert t["sensitivity"]["0.3"]["shift_witness"]["anchor"] == 1


def test_foreign_match_same_label_duplicate_and_multiple_gt_are_not_confusion():
    f = frame([GT, GT, GT], [{0: 0.9}, {0: 0.8}, {5: 0.7}],
              targets=((0, GT), (3, GT), (6, GT)), final=[0, 1, 2], owners=[0, None, None])
    out = diagnose(**f)
    for k in (1, 2):
        t = out[k]
        assert t["loose_confusion"] and not t["confusion"]
        assert t["confusion_witness"] is None
        assert [w["reason"] for w in t["wrong_final"]] == [
            "matched_elsewhere", "has_own_class", "ambiguous"
        ]
        assert t["sensitivity"]["0.3"]["local_count"] == 3


def test_no_local_or_no_geometry_cannot_be_counted_as_weak():
    tied = diagnose(**frame([GT], [{6: 0.001}], targets=((6, GT), (6, GT))))[0]
    assert tied["geometry_count"] == 1 and not tied["weak"]
    assert tied["levels"]["16"]["local"] is None
    near = diagnose(**frame([[0, 0, 3, 10]], [{6: 0.001}]))[0]
    assert near["geometry_max"] is None and not near["weak"]
    assert near["level_peaks"]["16"]["distance_geometry"] is None
    empty = diagnose(**frame([], []))[0]
    assert not empty["weak"] and not empty["sensitivity"]["0.3"]["eligible"]
    assert empty["best"] is None and empty["levels"]["8"]["center"] is None


@pytest.mark.parametrize("change", [
    dict(strides=[4]), dict(xy=[[0, np.inf]]), dict(boxes=[[0, 0, 2, -1]]),
    dict(scores=np.ones((1, 9), np.float16)), dict(scores=np.full((1, 9), np.nan, np.float32)),
    dict(thresholds=[1] * 8), dict(final=[0]), dict(final=[0, 0], owners=[None, None]),
    dict(final=[1], owners=[None]), dict(final=[0], owners=[1]),
    dict(final=[0], owners=[None]), dict(targets=[dict(raw_id=1, class_id=6, box=GT)]),
])
def test_reject_misaligned_evidence_and_invalid_owners(change):
    with pytest.raises(ValueError):
        diagnose(**(frame([GT], [{6: 0.9}]) | change))
