"""Hand examples for the cross-order comparison. No dataset or model needed."""

from copy import deepcopy

import pytest
from _night_zoom_order import (
    ARMS,
    FIRST,
    HISTORY,
    NEW,
    ORDERS,
    ROT,
    check_dose,
    check_order,
    conflicts,
    decomposition,
    order_id,
    pair_views,
    road,
    stability,
    supervision,
)


def test_only_two_new_orders_and_keep_adjacent_copies_of_seed_42():
    assert HISTORY == (42, 43, 44, 42)
    assert NEW == ((43, 44, 42, 42), (44, 42, 43, 42))
    order = NEW[0]
    rows = [dict(index=i, segment=i // 2, seed=s) for i, s in enumerate(
        (43, 43, 44, 44, 42, 42, 42, 42)
    )]
    check_order(order, rows, width=2)
    with pytest.raises(ValueError):
        check_order((43, 42, 44, 42), rows, width=2)
    with pytest.raises(ValueError):
        check_order(order, rows[:-2], width=2)
    rows[-1]["segment"] = 2
    with pytest.raises(ValueError):
        check_order(order, rows, width=2)


def views():
    rows = []
    for i, j in enumerate((1, 0, 1, 0)):
        images = ["other", "other"]
        images[j] = "x"
        row = dict(
            index=i * 2, segment=i, items=images, eligible=[j],
            safe_crops={str(j): [4, 256, 388, 472]},
            phase="steady" if i == 3 else "warmup",
        )
        for a, turns in ((ROT, (2, 3)), (FIRST, (0, 3))):
            row[a] = dict(
                applied_slots=[j] if i in turns else [],
                digests={str(j): "pixels"} if i in turns else {},
            )
        rows.append(row)
    return rows


REF = {"x": ([4, 256, 388, 472], "pixels")}


def test_budget_is_per_image_and_pass_even_if_slot_changes():
    actual = check_dose(views(), {"x": 2}, REF)
    assert actual == {ROT: {"x": [(2, 4), (3, 6)]}, FIRST: {"x": [(0, 0), (3, 6)]}}


@pytest.mark.parametrize("bad", ["shift", "pixels", "crop", "repeat", "identity", "boundary"])
def test_equal_counts_cannot_hide_wrong_views(bad):
    rows = views()
    if bad == "shift":
        rows[0][FIRST], rows[2][FIRST] = rows[2][FIRST], rows[0][FIRST]
    elif bad == "pixels":
        rows[3][ROT]["digests"]["0"] = "other"
    elif bad == "crop":
        rows[1]["safe_crops"]["0"][0] = 8
    elif bad == "repeat":
        rows[1] = deepcopy(rows[0])
    elif bad == "identity":
        rows[1]["items"][0] = "other"
    else:
        rows[3]["phase"] = "crossing"
    with pytest.raises(ValueError):
        check_dose(rows, {"x": 2}, REF)


def sample():
    rows = []
    for i, scale in enumerate((0.8, 0.2, 0.1, 0.1)):
        r = dict(
            image="x", raw_id=0, category=5, assigned_pass=1,
            segment=i, batch=i * 10 + 3, rotated=i in (1, 3), frontloaded=i in (0, 3),
        )
        for a, selected in ((ROT, r["rotated"]), (FIRST, r["frontloaded"])):
            mass = 5 if selected else 1
            r[a] = dict(
                positive=1, up=1, raise_l1=mass, clip=scale, post_raise_l1=mass * scale
            )
        rows.append(r)
    return rows


def test_timing_decomposition_depends_on_which_observations_are_paired():
    rows = sample()
    assert [y["batch"] for _, y in pair_views(rows)] == [13, 3, 23, 33]
    result = decomposition(rows)
    assert result["delta"] == pytest.approx(4.8 - 2.4)
    assert result["same_slot"] == pytest.approx(dict(signal=2.4, coefficient=0))
    assert result["same_view"] == pytest.approx(dict(signal=0, coefficient=2.4))
    rows[0][FIRST]["post_raise_l1"] = 0.5
    with pytest.raises(ValueError, match="reconcile"):
        decomposition(rows)


def test_reject_wrong_view_and_missing_or_repeated_exposures():
    rows = sample()
    with pytest.raises(ValueError, match="Incomplete"):
        list(pair_views(rows[:3]))
    with pytest.raises(ValueError, match="Duplicate"):
        list(pair_views([*rows, rows[0]]))
    rows[0]["frontloaded"] = False
    with pytest.raises(ValueError, match="Unmatched"):
        list(pair_views(rows))


def test_original_gt_loss_and_first_support_are_independent_of_timing_gain():
    rows = sample()
    for r in rows:
        for a, flag in ((ROT, "rotated"), (FIRST, "frontloaded")):
            if not r[flag]:
                r[a].update(up=0, raise_l1=0.0, post_raise_l1=0.0)
    base = {("x", 0): {"up": False, "positive": True}}
    result = supervision(rows[::-1], base, "up")
    assert result["earlier"] == 1 and result["later"] == 0
    assert result["lost"] == result["gained"] == 1
    assert result[ROT]["new"] == result[FIRST]["new"] == 2
    rows[2][FIRST]["positive"] = 0
    positive = supervision(rows, base, "positive")
    assert positive["existing"] == 1 and positive[FIRST]["existing_lost"] == 1
    assert positive[ROT]["existing_lost"] == positive[FIRST]["existing_never"] == 0
    with pytest.raises(ValueError):
        supervision(rows, {}, "positive")


def test_missing_clip_excludes_matched_object_not_an_observed_zero():
    rows = sample()
    rows[0][ROT].update(up=0, raise_l1=0.0, post_raise_l1=0.0)
    assert decomposition(rows)["common"] == 4
    rows[0][ROT]["post_raise_l1"] = None
    assert decomposition(rows)["excluded"] == 4
    assert decomposition(rows)["delta"] is None


def test_three_order_statistics_use_paired_differences_and_no_zero_division():
    reports = {
        order_id(o): {"up": {ROT: x, FIRST: y}}
        for o, (x, y) in zip(ORDERS, [(10, 12), (1, 0), (0, 4)], strict=True)
    }
    row = stability(reports)["up"]
    assert row["difference"] == dict(
        valid=3, missing=0, higher=2, lower=1, tied=0, minimum=-1, median=2, maximum=4
    )
    assert row["relative"]["valid"] == 2
    assert row["relative"]["median"] == pytest.approx(-0.4)
    reports.pop("42-43-44-42")
    with pytest.raises(ValueError):
        stability(reports)


def window(i, left, right):
    w = dict(start=i, road=1, extra_slots=1)
    for a, (p, x, y) in zip(ARMS, (left, right), strict=True):
        probe = dict(status="absent") if p is None else dict(status="ok", cosine=-1, projection=p)
        w[a] = dict(
            mixed=dict(status="ok", post=dict(head=x), source_conflicts={"p": probe}),
            original=dict(status="ok", post=dict(head=y)),
        )
    return w


def test_window_intersection_strict_boundaries_and_arm_specific_road_denominators():
    rows = [
        window(1, (-2, 1, 4), (-1, 1, 2)),
        window(3, (-1, 2, 2), (-3, 1, 5)),
        window(5, (None, 2, 0), (-2, 2, 5)),
    ]
    c = conflicts(rows, "p")
    assert (c["common"], c["new"], c["gone"]) == (2, [3], [1])
    assert c[ROT]["rate"] == c[FIRST]["rate"] == 0.5
    q = road(rows, "head", "post")
    assert (q["common"], q["new"], q["gone"]) == (2, [3], [1])
    assert q[ROT]["median"] == 0.625 and q[FIRST]["median"] == pytest.approx(0.35)
    rows[0][FIRST]["mixed"]["status"] = "overflow"
    assert road(rows, "head", "post")["common"] == 1
    assert road([], "head", "post")[ROT]["rate"] is None
