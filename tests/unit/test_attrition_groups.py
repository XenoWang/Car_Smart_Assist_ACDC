"""Hand-counted cases for loss rates and unequal source mixtures."""

import pytest
from _attrition_groups import compare_domains, standardized, summarize


def row(i, stage, *, area=256, pair=0, group="a", c=3):
    return dict(image=f"{group}/im", raw_id=i, stage=stage, group=group, class_id=c,
                pair_count=pair, area960=area)


def test_group_rate_conditional_denominators_and_exhaustion():
    rows = [row(i, "geometry") for i in range(3)] + [row(0, "threshold", group="b")]
    stats = summarize(rows)
    assert (stats["n"], stats["groups"]) == (4, 2)
    s = stats["stages"]
    assert s["geometry"]["rate"] == 0.75 and s["geometry"]["equal_group"] == 0.5
    assert s["threshold"] == dict(count=1, entered=1, conditional=1, rate=0.25, equal_group=0.5)
    assert s["best_class"]["conditional"] == 0
    assert s["nms"]["conditional"] is None and s["matched"]["count"] == 0
    assert summarize([])["stages"]["geometry"]["equal_group"] is None


def test_common_support_weights_and_additive_stage_gaps():
    # Shared cells have sizes (3, 1) and (2, 2), hence weights 1 and 2.
    # Both populations have additional disjoint cells in opposite overlap strata.
    a = [row(0, "geometry"), row(1, "geometry"), row(2, "matched"),
         row(3, "threshold", area=1024), row(4, "matched", area=1024),
         row(5, "matched", area=4096, pair=1)]
    b = [row(0, "best_class", group="b"), row(1, "matched", group="b", area=1024),
         row(2, "matched", group="b", area=4095), row(3, "geometry", group="b", area=4096)]
    report = standardized(a, b)
    assert (report["weight"], report["left_supported"], report["right_supported"]) == (3, 5, 3)
    assert [(t["band"], t["overlap"], t["weight"]) for t in report["cells"]] == [
        (1, False, 1), (2, False, 2), (3, False, 0), (3, True, 0)
    ]
    s = report["stages"]
    assert s["matched"] == pytest.approx(dict(left=4 / 9, right=2 / 3, delta=2 / 9))
    assert s["geometry"]["delta"] == pytest.approx(-2 / 9)
    assert s["threshold"]["delta"] == pytest.approx(-1 / 3)
    assert s["best_class"]["delta"] == pytest.approx(1 / 3)


def test_no_common_band_or_different_class_is_not_a_zero_effect():
    a = [row(0, "matched", area=255.99)]
    b = [row(1, "geometry")]
    no_overlap = standardized(a, b)
    assert no_overlap["weight"] == 0
    assert no_overlap["stages"]["geometry"] == dict(left=None, right=None, delta=None)
    with pytest.raises(ValueError, match="blend"):
        standardized(a, [row(1, "geometry", c=6)])


def test_visibility_keeps_unknown_and_truncated_out_of_the_reference():
    sample = [dict(row(0, "matched", c=c), source="acdc", condition="night") for c in (3, 6)]
    # Separate images for the two classes, one shared local recording.
    sample[1]["image"] = "a/next"
    for i, (occ, truncated) in enumerate([(None, False), (True, True), (False, False), (True, False)]):
        sample.append(dict(row(i, "threshold" if occ else "matched", group=f"b{i}"),
                           source="bdd", occluded=occ, truncated=truncated, selected=i == 0, prefix="b"))
    out = compare_domains(sample)
    assert out["3"]["samples"]["bdd"]["groups"] == 4
    assert out["3"]["bdd_prefix"]["groups"] == 1
    assert out["3"]["samples"]["bdd_rest"]["n"] == 3
    assert out["3"]["bdd_visibility"]["left_n"] == out["3"]["bdd_visibility"]["right_n"] == 1
    assert out["3"]["bdd_visibility"]["stages"]["threshold"]["delta"] == 1
    assert out["6"]["night_vs_bdd"]["weight"] == 0


@pytest.mark.parametrize("bad", [
    {"stage": "unknown"}, {"group": ""}, {"pair_count": -1}, {"area960": 0},
    {"area960": float("nan")}, {"raw_id": 0},
])
def test_reject_duplicates_or_invalid_metadata(bad):
    with pytest.raises(ValueError):
        summarize([row(0, "matched"), row(1, "matched") | bad])
