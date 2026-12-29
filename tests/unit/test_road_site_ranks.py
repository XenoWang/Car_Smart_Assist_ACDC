"""Hand counts for fixed, directional contrasts and provenance."""
import copy

import pytest

from _road_site_ranks import FIXED, compare, contrasts, scored


def test_site_sequence_weighting_ties_and_absent_group():
    left = [("a", 4), ("a", 4), ("a", 4), ("b", 0)]
    right = [("q", 1), ("q", 4)]
    # Six wins or ties contribute 3*(1+.5) out of eight.
    assert compare(left, right) == pytest.approx((4.5/8, .375))
    assert compare(right, left) == pytest.approx((3.5/8, .625))
    assert compare([], right) == (None, None)
    with pytest.raises(ValueError):
        compare([("a", float("nan"))], right)


def example():
    vec = [0.] * 64
    vec[45], vec[4], vec[42], vec[2] = 2., -1., 3., 4.
    point = dict(anchor=99, gt=0, stride=8, score=.8, feature=dict(contribution=vec))
    return dict(image="a", site="01", seq="a", views={"full":dict(anchors=[99], points=[point])},
                e=dict(audit=dict(origins=[["base", 0]]), eligible=[0]),
                outputs=[dict(kind="tiny", e_index=0, view="full", anchor=99, gt=0)])


def test_no_pooling_across_missing_sites_or_other_levels():
    assert FIXED == {8: (45, 4, 42), 16: (5, 41, 18)}
    f = example()
    g = copy.deepcopy(f)
    g["outputs"][0]["kind"] = "fragment"
    g["views"]["full"]["points"][0]["feature"]["contribution"][45] = 1.
    a, b = scored(f)[0], scored(g)[0]
    assert a["total"] == 10 and a["channels"] == {"45":2., "4":-1., "42":3.}
    rows = contrasts([a, b], ["01", "03"])
    totals = {r["statistic"]:r["auc"] for r in rows if r["auc"] is not None}
    assert totals == {"45":0., "4":.5, "42":.5, "sum":0., "share":0., "confidence":.5}
    assert len([r for r in rows if r["auc"] is not None]) == 6
    assert all(r["auc"] is None for r in rows if r["site"] != "01" or r["view"] != "full"
               or r["stride"] != 8 or r["right"] != "tiny")
    with pytest.raises(ValueError):
        contrasts([a], ["03"])


@pytest.mark.parametrize("fault", ["missing", "duplicate", "origin", "index", "feature"])
def test_changed_output_identity_fails(fault):
    f = example()
    if fault == "missing":
        f["outputs"].clear()
    elif fault == "duplicate":
        f["outputs"] *= 2
    elif fault == "origin":
        f["outputs"][0]["view"] = "local"
    elif fault == "index":
        f["outputs"][0]["anchor"] = 98
    else:
        f["views"]["full"]["points"][0]["feature"]["contribution"][0] = float("inf")
    with pytest.raises(ValueError):
        scored(f)
