"""Independent small-data oracles for the five-site, two-canvas comparison."""
from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import compare_yolo_canvas_sites as sites


def test_native_box_and_strict_tiny_area_boundary():
    # A 32x32 native box at half scale has exactly 256 input pixels.
    targets = sites.native_targets([[8, 0.5, 0.5, 0.25, 0.5],
                                    [8, 0.5, 0.5, 0.25, 0.25]], (64, 128), (32, 64))
    assert targets == [
        {"class_id": 8, "box": [48, 16, 80, 48], "input_area": 256},
        {"class_id": 8, "box": [48, 24, 80, 40], "input_area": 128},
    ]
    arms = {"current": {"matches": {"0": 0}, "fp": 2},
            "validator_canvas": {"matches": {"0": 0, "1": 1}, "fp": 1}}
    assert sites.frame_counts(targets, arms) == Counter(
        images=1, gt=2, tiny=1, both=0, gained=1, lost=0, neither=0, current_fp=2, trial_fp=1)


def test_equal_site_mean_and_pooled_recall_are_distinct():
    # A gains two targets among nine; B loses its only target.
    counts = {"A": Counter(images=10, gt=12, tiny=9, both=1, gained=2, lost=0, neither=6,
                           current_fp=1, trial_fp=2),
              "B": Counter(images=20, gt=2, tiny=1, both=0, gained=0, lost=1, neither=0,
                           current_fp=0, trial_fp=1)}
    out = sites.summarize(counts)
    assert out["micro"]["current"]["tiny_recall"] == pytest.approx(2 / 10)
    assert out["micro"]["validator_canvas"]["tiny_recall"] == pytest.approx(3 / 10)
    assert out["micro"]["delta_recall_pp"] == pytest.approx(10)
    assert out["macro"]["current"]["tiny_recall"] == pytest.approx((1 / 9 + 1) / 2)
    assert out["macro"]["validator_canvas"]["tiny_recall"] == pytest.approx(1 / 6)
    assert out["micro"]["validator_canvas"]["fp_per_image"] == pytest.approx(3 / 30)
    assert out["macro"]["validator_canvas"]["fp_per_image"] == pytest.approx((2 / 10 + 1 / 20) / 2)
    assert out["sites"]["A"]["current"]["within_research_budget"]
    assert not out["sites"]["A"]["validator_canvas"]["within_research_budget"]
    assert out["site_directions"] == {"improved": 1, "tied": 0, "worse": 1}


def test_both_neither_and_bidirectional_switches_are_counted_once():
    gt = [{"input_area": 64}] * 4
    arms = {"current": {"matches": {"0": 0, "1": 1}, "fp": 0},
            "validator_canvas": {"matches": {"1": 2, "2": 0}, "fp": 3}}
    counts = sites.frame_counts(gt, arms)
    assert [counts[k] for k in ("both", "gained", "lost", "neither")] == [1, 1, 1, 1]
    assert sites.summarize({"only": counts})["site_directions"] == {"improved": 0, "tied": 1, "worse": 0}


def site_row(split, site, digest):
    return {"split": split, "official_split": "test" if split == "test" else "train", "sequence": site,
            "sha256": digest, "roi_mask": "roi.png", "supervised_classes": [8],
            "dataset": "lost_and_found", "image": split + "/" + site + "/" + digest + ".png"}


@pytest.mark.parametrize(("change", "reason"), [
    ("same_site", "site overlaps"), ("same_image", "pixels overlap"), ("missing_roi", "supervision"),
    ("wrong_split", "supervision"), ("duplicate_path", "Duplicate frame"), ("missing_site", "cohort changed"),
])
def test_frozen_cohort_rejects_leakage_and_missing_supervision(monkeypatch, change, reason):
    monkeypatch.setattr(sites, "SITE_SUPPORT", {"T": (1, 1, 1)})
    trial = site_row("test", "T", "a")
    dev = site_row("train", "D", "b")
    assert sites.select_sites({"images": [trial, dev]}) == [trial]
    rows = [trial, dev]
    if change == "same_site":
        dev["sequence"] = "T"
    elif change == "same_image":
        dev["sha256"] = "a"
    elif change == "missing_roi":
        trial["roi_mask"] = ""
    elif change == "wrong_split":
        trial["official_split"] = "train"
    elif change == "duplicate_path":
        rows.append(dict(trial))
    elif change == "missing_site":
        rows = [dev]
    with pytest.raises(ValueError, match=reason):
        sites.select_sites({"images": rows})
