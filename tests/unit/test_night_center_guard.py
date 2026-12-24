"""Hand-computed examples for full-image protection of existing effective centers."""

from copy import deepcopy

import numpy as np
import pytest
from _night_center_guard import compare_guard, expected_veto, join_measured, verify_membership
from _night_zoom_fallback import centers, stored_box

from car_smart_assist.data.night_center_guard import choose_guarded_view
from car_smart_assist.data.night_zoom_fallback import NightView


def label(i, box, category=0, *, loaded=True):
    x, y, r, b = box
    return dict(
        raw_id=i, loaded_id=i if loaded else None, category=category, canvas=box,
        raw_area=(r - x) * (b - y) / 1.44,
    )


def whole(items):
    packed = []
    for q in sorted((v for v in items if v["loaded_id"] is not None), key=lambda v: v["loaded_id"]):
        x, y, r, b = q["canvas"]
        packed.append([q["category"], (x + r) / 2304, (y + b) / 2304, (r - x) / 1152, (b - y) / 1152])
    return np.asarray(packed, dtype=np.float32).reshape(-1, 5)


def loss_scene(right):
    return [
        label(0, (99.5, 571, 101.75, 573.75)),
        label(1, (right - 10, 550, right, 560), 7),
    ]


@pytest.mark.parametrize(("right", "scale"), [(570, 2), (756, 1.5), (906, 1.25)])
def test_loss_at_each_low_scale_returns_the_whole_image_immediately(right, scale):
    items = loss_scene(right)
    inputs = whole(items)
    snapshot = inputs.copy()
    result = choose_guarded_view(items, inputs)
    # (100, 572) is the only whole-image center. The far train forces a low scale.
    assert centers(items[0]["canvas"]) == [1, 0, 0]
    assert result.candidate.scale == scale
    assert centers(stored_box(result.candidate.project(items[0]["canvas"]))) == [0, 0, 0]
    assert result.lost_ids == (0,) and result.view == NightView()
    assert choose_guarded_view(items[::-1], inputs) == result
    np.testing.assert_array_equal(inputs, snapshot)


def test_horizontal_and_vertical_candidates_from_different_levels_do_not_combine():
    items = loss_scene(570)
    result = choose_guarded_view(items, whole(items))
    # Contains x=4 at stride 8 and y=568 at stride 16, but no same-level pair.
    assert result.candidate.project(items[0]["canvas"]) == (0, 566, 4.5, 571.5)
    assert result.view.scale == 1


@pytest.mark.parametrize(
    ("box", "counts"),
    [((103.5, 567, 105.75, 569.75), [0, 1, 0]), ((111.5, 559, 113.75, 561.75), [0, 0, 1])],
)
def test_single_coarse_center_also_triggers_the_guard(box, counts):
    items = [label(0, box), label(1, (560, 550, 570, 560), 7)]
    result = choose_guarded_view(items, whole(items))
    assert centers(box) == counts
    assert result.candidate.scale == 2
    assert result.lost_ids == (0,) and result.view.scale == 1


@pytest.mark.parametrize("category", range(8))
def test_non_tiny_loss_in_any_class_overrides_a_gain_elsewhere(category):
    items = [
        label(0, (84.5, 569, 87.5, 572), 5),
        label(1, (99, 500, 101.5, 560), category),
        label(2, (560, 550, 570, 560), 7),
    ]
    result = choose_guarded_view(items, whole(items))
    assert items[1]["raw_area"] > 64
    assert result.candidate == NightView(2, 169, 324)
    # Trigger recovers (4, 564), but box 1 moves into x=[29,34] without a center.
    assert centers(items[0]["canvas"]) == [0, 0, 0]
    assert centers(result.candidate.project(items[0]["canvas"])) == [1, 0, 0]
    assert result.lost_ids == (1,)
    assert result.view == NightView()


def test_two_losses_are_both_reported_without_using_loaded_ids_as_raw_ids():
    items = [
        label(0, (110, 520, 111.5, 537), 2, loaded=False),
        dict(label(1, (99.5, 571, 101.75, 573.75), 5), loaded_id=0),
        dict(label(2, (99.5, 579, 101.75, 581.75)), loaded_id=1),
        dict(label(3, (560, 550, 570, 560), 6), loaded_id=2),
    ]
    result = choose_guarded_view(items, whole(items))
    assert result.lost_ids == (1, 2)
    assert result.view == NightView()


def test_filtered_raw_box_does_not_veto_and_still_limits_the_crop():
    items = [
        label(0, (99.2, 571, 101, 573.75), 5, loaded=False),
        dict(label(1, (560, 550, 570, 560), 7), loaded_id=0),
    ]
    assert centers(items[0]["canvas"]) == [1, 0, 0]
    result = choose_guarded_view(items, whole(items))
    assert result.lost_ids == () and result.view == NightView(2, 198, 324)
    assert result.view.project(items[0]["canvas"])[0] == pytest.approx(.4)


def test_whole_image_uses_actual_float32_labels_at_strict_grid_edges():
    items = loss_scene(570)
    items[0] = label(0, (100, 571, 102.25, 573.75))
    # Raw x=100 lies on the open boundary. Two valid, subpixel loader round trips
    # on either side must not be replaced by the ideal original coordinate.
    a, b = whole(items), whole(items)
    a[0, 1] -= np.float32(0.0002 / 1152)
    b[0, 1] += np.float32(0.0002 / 1152)
    assert choose_guarded_view(items, a).lost_ids == (0,)
    assert choose_guarded_view(items, b).lost_ids == ()


def test_losing_a_layer_and_a_point_is_allowed_if_another_layer_survives():
    items = [
        label(0, (618.5, 506.5, 623.5, 519), 5),
        label(1, (125, 565, 135, 575), 2),
        label(2, (1020, 555, 1030, 565), 1),
    ]
    result = choose_guarded_view(items, whole(items))
    assert result.candidate == NightView(1.25, 144, 81)
    assert centers(items[0]["canvas"]) == [2, 0, 0]
    assert centers(result.candidate.project(items[0]["canvas"])) == [0, 1, 0]
    assert result.lost_ids == () and result.view == result.candidate


def test_all_previously_unsupported_boxes_can_recover():
    items = [label(0, (100.25, 569, 103, 572)), label(1, (561, 561, 563.5, 563.5), 5)]
    assert not any(sum(centers(t["canvas"])) for t in items)
    result = choose_guarded_view(items, whole(items))
    assert result.view.scale == 2 and not result.lost_ids
    assert sum(centers(result.view.project(items[0]["canvas"]))) > 0


def test_original_threefold_no_trigger_and_no_feasible_window_are_preserved():
    for items, expected in (
        ([label(0, (572, 572, 580, 580), 5)], NightView(3, 1152, 648)),
        ([label(0, (560, 550, 570, 560), 7)], NightView()),
        (loss_scene(1090), NightView()),
        ([], NightView()),
    ):
        result = choose_guarded_view(items, whole(items))
        assert result.view == result.candidate == expected and not result.lost_ids


def test_the_low_scale_guard_does_not_change_an_original_threefold_choice():
    # The old safe 3x lattice forces the left edge to 68. The original
    # center x=100 maps to x=96, between the nearest grid columns 92 and 100.
    items = [label(0, (98.875, 571, 101.125, 573.75)), label(1, (68, 554, 78, 564), 6)]
    view = choose_guarded_view(items, whole(items))
    assert view.candidate == NightView(3, 204, 648)
    assert centers(items[0]["canvas"]) == [1, 0, 0]
    assert centers(view.candidate.project(items[0]["canvas"])) == [0, 0, 0]
    assert view.view == view.candidate and view.lost_ids == ()


@pytest.mark.parametrize("bad", ["raw", "loaded", "missing", "class", "box", "nan", "half"])
def test_reject_ambiguous_alignment_and_invalid_labels(bad):
    items = loss_scene(570)
    labels = whole(items)
    if bad == "raw":
        items[1]["raw_id"] = 0
    elif bad == "loaded":
        items[1]["loaded_id"] = 0
    elif bad == "missing":
        items[0]["loaded_id"] = None
    elif bad == "class":
        labels[0, 0] = 7
    elif bad == "box":
        labels[1, 1] += np.float32(1 / 1152)
    elif bad == "nan":
        labels[0, 2] = np.nan
    else:
        labels = labels.astype(np.float16)
    with pytest.raises(ValueError):
        choose_guarded_view(items, labels)


def event(image, before, after, guarded):
    def sample(values, scale):
        return dict(loaded=True, scale=scale, effective=values, geometric=values)
    return dict(
        image=image, raw_id=0, category=0, raw_area=12, source="local", canvas=[1, 2, 3, 4],
        whole=sample(before, 1), safe3=sample(before, 1),
        to1_25=sample(after, 1.5), guarded=sample(guarded, 1 if after != guarded else 1.5),
    )


def test_identical_totals_do_not_prove_recovered_membership():
    empty, hit = [0, 0, 0], [1, 0, 0]
    rows = [event("a", empty, hit, hit), event("b", hit, empty, hit), event("c", empty, empty, empty)]
    assert expected_veto(rows) == {"b": [0]}
    result = verify_membership(rows)
    assert result["recovered"] == [("a", 0)] and result["rescued"] == [("b", 0)]
    assert result["after"] == 2 and result["lost"] == []
    rows[0]["guarded"], rows[2]["guarded"] = rows[2]["guarded"], rows[0]["guarded"]
    with pytest.raises(ValueError, match="identity"):
        verify_membership(rows)


def test_layer_turnover_is_not_a_total_loss():
    rows = [event("a", [2, 0, 0], [0, 1, 0], [0, 1, 0])]
    result = compare_guard(rows, "safe3")
    assert result["effective"]["lost_all"] == 0
    assert result["effective"]["retained_fewer"] == 1
    assert result["by_stride"]["8"]["lost_ids"] == [("a", 0)]
    assert result["by_stride"]["16"]["gained_ids"] == [("a", 0)]


def test_join_by_image_and_raw_id_rejects_missing_duplicate_or_relabelled_records():
    rows = [event(name, [0, 0, 0], [1, 0, 0], [1, 0, 0]) for name in ("a", "b")]
    fresh = [dict(deepcopy(r), veto=False) for r in reversed(rows)]
    assert [r["image"] for r in join_measured(rows, fresh)] == ["a", "b"]
    with pytest.raises(ValueError, match="denominator"):
        join_measured(rows, fresh[:1])
    with pytest.raises(ValueError, match="Repeated"):
        join_measured(rows, [fresh[0], fresh[0]])
    fresh[0]["category"] = 7
    with pytest.raises(ValueError, match="Changed original label"):
        join_measured(rows, fresh)
