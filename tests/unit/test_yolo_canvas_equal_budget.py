"""Hand-calculated operating points and per-target retention for the paired canvas study."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import compare_yolo_canvas_equal_budget as study


def test_eight_false_positives_fit_87_images_but_nine_do_not():
    assert study.budget_threshold([0.75] * 8, 87) == float(np.float32(0.001))
    # Eight stronger errors consume the whole budget. Including score 1/2 admits the ninth.
    assert study.budget_threshold([0.5] + [0.75] * 8, 87) == 0.5 + 2 ** -24


def test_tied_false_positives_crossing_the_boundary_are_all_excluded():
    # Twenty images permit two errors. Both half-score errors share the last slot.
    scores = [0.5, 0.25, 0.75, 0.5]
    threshold = study.budget_threshold(scores, 20)
    assert threshold == 0.5 + 2 ** -24
    assert sum(s >= threshold for s in scores) == 1


def test_a_small_cohort_has_zero_budget_and_score_one_can_be_infeasible():
    assert study.budget_threshold([], 9) == float(np.float32(0.001))
    with pytest.raises(ValueError, match="No feasible"):
        study.budget_threshold([1.0], 9)
    assert study.budget_threshold([1.0], 10) == float(np.float32(0.001))


@pytest.mark.parametrize("scores,images", [([], 0), ([0.0005], 10), ([float("nan")], 40)])
def test_invalid_calibration_inputs_are_rejected(scores, images):
    with pytest.raises(ValueError):
        study.budget_threshold(scores, images)


def test_score_prefix_counts_only_eligible_unassigned_obstacles():
    boxes = [[0, 0, 8, 8, score, 8] for score in (0.75, 0.5, 0.25, 0.875)]
    arm = {"native_detections": boxes, "eligible": [0, 1, 2], "matches": {"3": 0}}
    kept, errors = study.operating_point(arm, 0.5)
    assert kept == [(boxes[0], "3"), (boxes[1], None)]
    assert errors == [0.5]


def test_calibration_isolated_from_other_splits_and_datasets():
    selected = dict(dataset="lost_and_found", split="calibration", official_split="train",
                    sequence=study.CAL_SITE, sha256="a", image="cal/a", roi_mask="r", supervised_classes=[8])
    other = dict(selected, split="test", official_split="test", sequence="other", sha256="b", image="test/b")
    traffic = dict(selected, dataset="acdc", supervised_classes=[0])
    assert study.calibration_rows({"images": [traffic, other, selected]}) == [selected]
    for key in ("sequence", "sha256", "image"):
        with pytest.raises(ValueError, match="overlaps"):
            study.calibration_rows({"images": [selected, {**other, key: selected[key]}]})
    with pytest.raises(ValueError, match="supervision"):
        study.calibration_rows({"images": [dict(selected, roi_mask="")]})


def test_target_history_and_signed_net_retention_use_different_denominators():
    # Four tiny targets and one boundary-sized target. Old: gain/gain/loss/both; new: loss/both/gain/loss.
    def frame(current, trial):
        return {"image": "img", "source_file_sha256": "digest", "site": "site",
                "targets": [{"input_area": n} for n in (16, 32, 48, 64, 256)],
                "arms": {"current": {"matches": {str(i): i for i in current}},
                         "validator_canvas": {"matches": {str(i): i for i in trial}}}}
    previous, locked = frame([2, 3], [0, 1, 3, 4]), frame([0, 1, 3], [1, 2])
    counts = study.transitions(previous, locked)
    assert counts == Counter({("gained", "lost"): 1, ("gained", "both"): 1,
                              ("lost", "gained"): 1, ("both", "lost"): 1})
    report = study.retention(counts)
    assert (report["old_net"], report["new_net"], report["change"], report["net_retention_ratio"]) == (1, -1, -2, -1)
    assert report["old_to_new"]["gained"] == {"both": 1, "gained": 0, "lost": 1, "neither": 0}
    assert study.retention(Counter({("both", "gained"): 1}))["net_retention_ratio"] is None
    with pytest.raises(ValueError, match="identity"):
        study.transitions(previous, {**locked, "source_file_sha256": "different"})


def test_changed_persisted_lock_stops_evaluation_before_source_data_access(tmp_path):
    import hashlib

    lock = tmp_path / "threshold_lock.json"
    original = b'{"thresholds":{"current":0.25,"validator_canvas":0.5}}'
    digest = hashlib.sha256(original).hexdigest()
    lock.write_bytes(original.replace(b"0.5", b"0.25"))
    with pytest.raises(ValueError, match="lock changed"):
        study.evaluate(tmp_path, digest, {}, {}, [])


def test_empty_roi_frames_stay_paired_and_only_valid_images_fund_the_budget():
    from compare_yolo_canvas_sites import summarize

    # Ten listed frames, nine have a scoring region. One FP exceeds 0.1 per valid image.
    counts = Counter(images=10, gt=2, tiny=2, both=1, neither=1, gained=0, lost=0,
                     current_fp=1, trial_fp=0, valid_roi_images=9)
    report = summarize({"location": counts})
    for row in (report["micro"], report["sites"]["location"]):
        assert (row["images"], row["valid_roi_images"], row["tiny"]) == (10, 9, 2)
        assert row["current"]["tiny_recall"] == 0.5
        assert row["current"]["fp_per_image"] == pytest.approx(1 / 9)
        assert row["current"]["fp_per_listed_image"] == 0.1
        assert not row["current"]["within_research_budget"]
        assert row["validator_canvas"]["within_research_budget"]
    assert report["macro"]["current"]["fp_per_image"] == pytest.approx(1 / 9)
