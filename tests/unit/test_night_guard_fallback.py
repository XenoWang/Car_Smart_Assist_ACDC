"""Hand-labeled retry paths and negative controls for the sixth night geometry arm."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from _night_guard_fallback import (
    FALLBACK,
    GUARD,
    SIXTH,
    VIEWS,
    check_search,
    compare_views,
    neighbor_recovery,
    profile,
    retained_members,
    single_centers,
)
from _night_zoom_fallback import centers, stored_box

from car_smart_assist.data.night_center_guard import choose_guarded_fallback, choose_guarded_view
from car_smart_assist.data.night_zoom_fallback import NightView, choose_fallback


def item(i, box, category=0, *, filtered=False):
    l, t, r, b = box
    return dict(raw_id=i, loaded_id=None if filtered else i, canvas=box,
                raw_area=(r-l)*(b-t)/1.44, category=category)


def whole(items):
    packed = []
    for q in sorted((x for x in items if x["loaded_id"] is not None), key=lambda x: x["loaded_id"]):
        x, y, r, b = q["canvas"]
        packed.append([q["category"], (x+r)/2304, (y+b)/2304, (r-x)/1152, (b-y)/1152])
    return np.asarray(packed, dtype=np.float32).reshape(-1, 5)


def scene(box, right=570):
    return [item(0, box), item(1, (right-10, 550, right, 560), 7)]


def reference(items):
    result = []
    for q in items:
        decoded = None if q["loaded_id"] is None else stored_box(q["canvas"])
        result.append(dict(raw_id=q["raw_id"], loaded_id=q["loaded_id"], decoded=decoded,
                           effective=centers(decoded)))
    return result


@pytest.mark.parametrize("category", range(8))
def test_any_protected_class_can_force_a_lower_crop_with_a_separate_trigger(category):
    # The first box has (100,572). At 2x its y interval is (566,571.5).
    # At 1.5x (4,572) is inside. The far pedestrian is the independent trigger.
    labels = [item(0, (99.5, 571, 103, 573.75), category), item(1, (564, 550, 570, 556), 5)]
    original = deepcopy(labels)
    values = whole(labels)
    baseline = values.copy()
    fourth, _ = choose_fallback(labels, minimum=1.25)
    fifth = choose_guarded_view(labels, values)
    sixth = choose_guarded_fallback(labels, values)
    assert fourth == fifth.candidate == NightView(2, 199, 324)
    assert fifth.lost_ids == (0,) and fifth.view == NightView()
    assert sixth.view == NightView(1.5, 149, 162)
    assert sixth.view.project(labels[0]["canvas"]) == (.25, 568.5, 5.5, 572.625)
    assert [(s.scale, s.reason, s.lost_ids) for s in sixth.attempts] == [
        (3, "no_common_window", ()), (2, "lost_centers", (0,)), (1.5, "zoom", ())
    ]
    assert choose_guarded_fallback(labels[::-1], values) == sixth
    assert labels == original
    np.testing.assert_array_equal(values, baseline)


@pytest.mark.parametrize("right,expected", [
    (570, ["no_common_window", "lost_centers", "lost_centers", "zoom"]),
    (756, ["no_common_window", "no_window", "lost_centers", "zoom"]),
])
def test_retry_uses_the_original_reference_after_both_geometry_and_center_rejections(right, expected):
    labels = scene((99.5, 570.5, 103, 573), right)
    result = choose_guarded_fallback(labels, whole(labels))
    # The same target loses its point at 2x and 1.5x, so an intermediate
    # reference would release the second bad crop. Only 1.25x contains (4,572).
    assert [step.reason for step in result.attempts] == expected
    assert result.attempts[2].lost_ids == (0,)
    assert result.view == NightView(1.25, 124, 81)
    assert result.view.project(labels[0]["canvas"]) == (.375, 569.125, 4.75, 572.25)
    assert check_search(labels, reference(labels), result)[-1]["offset"] == [124, 81]


def test_each_retry_rechecks_other_labels_and_uses_raw_ids_after_filtering():
    # Raw 0 is filtered on the whole view but safe at all three low scales.
    # 2x loses raw 1, 1.5x loses raw 2, then 1.25x keeps both (4,572) and (4,580).
    labels = [
        item(0, (210, 520, 211.875, 538), 3, filtered=True),
        dict(item(1, (99.5, 571, 103, 573.75)), loaded_id=0),
        dict(item(2, (99.5, 579, 103, 582.5), 4), loaded_id=1),
        dict(item(3, (560, 550, 570, 560), 7), loaded_id=2),
    ]
    result = choose_guarded_fallback(labels, whole(labels))
    assert [step.lost_ids for step in result.attempts] == [(), (1,), (2,), ()]
    assert result.view == NightView(1.25, 124, 81)
    assert [centers(result.view.project(q["canvas"])) for q in labels[1:3]] == [[1, 0, 0]]*2
    assert check_search(labels, reference(labels), result)[1]["lost_ids"] == [1]


def test_rejected_candidate_cannot_drop_a_filtered_constraint_on_smaller_views():
    labels = scene((99.5, 571, 103, 573.75))
    labels.append(item(2, (210, 520, 211.25, 538), 3, filtered=True))
    result = choose_guarded_fallback(labels, whole(labels))
    assert [step.reason for step in result.attempts] == [
        "no_common_window", "lost_centers", "size_or_aspect", "size_or_aspect"
    ]
    assert result.view == NightView()
    assert result.attempts[1].lost_ids == (0,)
    assert all(step.candidate is None for step in result.attempts[2:])


@pytest.mark.parametrize("right,count", [(570, 3), (756, 2), (906, 1)])
def test_all_lower_scales_vetoed_returns_unchanged_whole(right, count):
    labels = scene((99.5, 571, 101.75, 573.75), right)
    result = choose_guarded_fallback(labels, whole(labels))
    assert result.view == NightView()
    assert [step.scale for step in result.attempts] == [3, 2, 1.5, 1.25]
    assert [step.lost_ids for step in result.attempts if step.lost_ids] == [(0,)] * count
    assert check_search(labels, reference(labels), result)[-1]["reason"] == "lost_centers"


@pytest.mark.parametrize("labels,view,reason", [
    ([], NightView(), "no_tiny"),
    ([item(0, (572, 572, 580, 580), 2)], NightView(), "no_tiny"),
    ([item(0, (572, 572, 580, 580), 5)], NightView(3, 1152, 648), "zoom"),
    (scene((100, 550, 106, 556)), NightView(2, 200, 324), "zoom"),
])
def test_safe_success_and_non_trigger_stop_immediately(labels, view, reason):
    result = choose_guarded_fallback(labels, whole(labels))
    assert result.view == view
    assert result.attempts[-1].reason == reason
    assert len(result.attempts) == (2 if view.scale == 2 else 1)


def test_guard_reads_loader_precision_even_for_a_point_on_the_raw_edge():
    labels = scene((100, 571, 102.25, 573.75))
    a = whole(labels)
    b = a.copy()
    a[0, 1] -= np.float32(.0002 / 1152)
    b[0, 1] += np.float32(.0002 / 1152)
    assert choose_guarded_fallback(labels, a).attempts[1].lost_ids == (0,)
    assert choose_guarded_fallback(labels, b).view == NightView(2, 200, 324)


@pytest.mark.parametrize("bad", ["order", "duplicate", "class", "missing", "dtype"])
def test_invalid_whole_identity_is_never_silently_retried(bad):
    labels = scene((99.5, 570.5, 103, 573))
    source = whole(labels)
    if bad == "order":
        source = source[::-1]
    elif bad == "duplicate":
        labels[1]["raw_id"] = 0
    elif bad == "class":
        source[0, 0] = 4
    elif bad == "missing":
        source = source[:1]
    else:
        source = source.astype(np.float64)
    with pytest.raises(ValueError):
        choose_guarded_fallback(labels, source)


@pytest.mark.parametrize("bad", ["skip", "wrong_loss", "wrong_final", "moved", "extra"])
def test_trace_audit_rejects_wrong_identity_even_if_the_last_view_looks_safe(bad):
    labels = scene((99.5, 570.5, 103, 573))
    result = choose_guarded_fallback(labels, whole(labels))
    steps = list(result.attempts)
    if bad == "skip":
        steps.pop(1)
    elif bad == "wrong_loss":
        steps[2] = replace(steps[2], lost_ids=(1,))
    elif bad == "wrong_final":
        result = replace(result, view=NightView())
    elif bad == "moved":
        steps[-1] = replace(steps[-1], candidate=NightView(1.25, 123, 81))
    else:
        steps.append(steps[-1])
    with pytest.raises(ValueError):
        check_search(labels, reference(labels), replace(result, attempts=tuple(steps)))


def record(i, fourth, fifth, sixth, *, image="frame"):
    def view(counts):
        return dict(loaded=True, geometric=counts, effective=counts, scale=1)
    r = dict(image=image, raw_id=i, category=0, source="local", raw_area=32)
    r.update({a: view(fourth) for a in VIEWS})
    r[GUARD], r[SIXTH] = view(fifth), view(sixth)
    return r


def test_migration_and_equal_totals_cannot_hide_cross_layer_or_full_losses():
    a, b, c, zero = [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]
    rows = [record(i, old, old, new) for i, (old, new) in enumerate(
        [(a, b), (b, c), (c, a), (zero, a), (a, zero)]
    )]
    report = compare_views(rows, GUARD)
    assert report["effective"]["net_boxes"] == report["effective"]["net_points"] == 0
    assert report["lost_ids"] == [("frame", 4)]
    assert report["gained_ids"] == [("frame", 3)]
    assert report["retained_changed_layers"] == [("frame", i) for i in (0, 1, 2)]
    assert report["by_stride"]["8"]["lost_ids"] == [("frame", 0), ("frame", 4)]
    assert report["by_stride"]["16"]["gained_ids"] == [("frame", 0)]
    assert report["singles"] == dict(
        before=3, after=3, kept=[("frame", 0)], zero_to_one=[("frame", 3)],
        one_to_zero=[("frame", 4)], one_to_many=[("frame", 1)], many_to_one=[("frame", 2)],
    )
    matched = retained_members(rows, {("frame", 4)}, {("frame", 0)})
    assert matched["supported"] == 4 and matched["missing_recoveries"] == [("frame", 4)]
    assert matched["preserved_rescues"] == [("frame", 0)]
    assert profile(rows, SIXTH)["points"] == 5
    with pytest.raises(ValueError, match="Repeated"):
        compare_views([*rows, rows[0]], FALLBACK)


def test_neighbor_accounting_caps_surplus_on_each_box_and_counts_regression():
    rows = [
        record(i, [6, 0, 0], [2, 0, 0], [x, y, 0])
        for i, (x, y) in enumerate([(0, 1), (2, 0), (2, 2), (6, 0), (10, 0)])
    ]
    report = neighbor_recovery(rows)
    assert report["counts"] == dict(further_loss=1, same=1, partial=1, full=1, above=1)
    assert (report["gap"], report["regained"], report["remaining"]) == (20, 10, 11)
    assert (report["above"], report["further_loss"], report["fraction"]) == (4, 1, .5)
    assert report["rows"][2]["by_stride_change"] == [0, 2, 0]
    assert neighbor_recovery([])["fraction"] is None
    with pytest.raises(ValueError, match="reduction"):
        neighbor_recovery([record(7, [1, 0, 0], [2, 0, 0], [3, 0, 0])])


def test_shared_single_center_requires_same_image_loaded_label_and_strict_interior():
    one, empty = [0, 1, 0], [0, 0, 0]
    labels = [record(i, one, one, one) for i in range(4)]
    labels.append(record(1, one, one, one, image="other"))
    for r in labels:
        r[SIXTH]["decoded"] = [6, 566, 10, 570]
    labels[2][SIXTH].update(decoded=[8, 566, 10.5, 570], effective=empty)
    labels[3][SIXTH].update(decoded=None, effective=empty, loaded=False)
    values = single_centers(labels, SIXTH)
    assert [t["xy"] for t in values] == [[8, 568]]*3
    assert [t["shared"] for t in values] == [[1], [0], []]
    assert all(t["stride"] == 16 for t in values)
    labels[0][SIXTH]["effective"] = [1, 0, 0]
    with pytest.raises(ValueError, match="Invalid single"):
        single_centers(labels, SIXTH)
