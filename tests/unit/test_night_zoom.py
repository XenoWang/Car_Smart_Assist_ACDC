"""Hand-derived checks for the nested, equal-exposure training view comparison."""

import pytest
import torch
from _night_zoom import choose_pivot, magnify, paired_changes, project


def label(i, box, cls=0, area=25):
    return dict(raw_id=i, canvas=box, raw_area=area, category=cls, loaded_id=i)


def test_centered_views_are_nested_and_recover_short_side_without_changing_identity():
    rows = [
        label(0, (10, 500, 18, 510), 2),
        label(1, (310, 500, 322, 510), 7),
        dict(label(2, (575, 571, 577, 581), 5), loaded_id=None),
    ]
    pivot, reason = choose_pivot(rows)
    assert reason == "zoom" and pivot is not None
    # Use the known center separately. Ranking can move a window to retain the train.
    rect2, a = project(rows, (576, 324), 2)
    rect3, b = project(rows, (576, 324), 3)
    assert rect2 == (288, 414, 864, 738)
    assert rect3 == (384, 468, 768, 684)
    assert a[0]["view_box"] is None and b[1]["view_box"] is None
    assert a[1]["view_box"] == [44, 424, 68, 444]
    assert a[2]["view_box"] == [574, 566, 578, 586]
    assert b[2]["view_box"] == [573, 561, 579, 591]
    assert (a[2]["loaded_id"], b[2]["loaded_id"], rows[2]["loaded_id"]) == (1, 0, None)
    assert b[2]["raw_id"] == 2 and b[2]["raw_area"] == 25


@pytest.mark.parametrize("cls", [0, 5])
def test_tiny_threshold_and_center_tiebreak(cls):
    target = label(0, (572, 572, 580, 580), cls, 63.99)
    assert choose_pivot([target]) == ((576, 324), "zoom")
    assert choose_pivot([dict(target, raw_area=64)]) == (None, "no_tiny")
    assert choose_pivot([dict(target, category=6)]) == (None, "no_tiny")
    assert choose_pivot([]) == (None, "no_tiny")


def test_no_safe_pair_for_cut_or_still_filtered_labels():
    target = label(0, (572, 572, 580, 580))
    surrounding = label(1, (1, 260, 1151, 890), 1)
    assert choose_pivot([target, surrounding]) == (None, "no_safe_pair")
    # At 2x the one-pixel width becomes exactly 2, failing the strict threshold.
    assert choose_pivot([label(0, (575, 560, 576, 580))]) == (None, "no_safe_pair")
    with pytest.raises(ValueError, match="Truncated"):
        project([target, surrounding], (576, 324), 2)


def test_edge_contact_is_outside_but_even_a_sliver_cannot_be_dropped():
    edge = label(0, (280, 500, 288, 520), 4)
    _, rows = project([edge], (576, 324), 2)
    assert rows[0]["view_box"] is None
    with pytest.raises(ValueError, match="Truncated"):
        project([dict(edge, canvas=(280, 500, 288.01, 520))], (576, 324), 2)
    with pytest.raises(ValueError, match="pivot"):
        project([edge], (575, 324), 3)
    with pytest.raises(ValueError, match="canvas"):
        choose_pivot([dict(edge, category=0, canvas=(-1, 500, 280, 520))])


def test_joint_selection_keeps_the_larger_tiny_cluster_not_the_middle():
    rows = [
        label(0, (5, 320, 11, 326)),
        label(1, (65, 350, 70, 360), 5),
        label(2, (570, 570, 574, 577)),
    ]
    pivot, _ = choose_pivot(rows)
    for factor in (2, 3):
        _, projected = project(rows, pivot, factor)
        assert [r["raw_id"] for r in projected if r["view_box"] is not None][:2] == [0, 1]
    _, narrow = project(rows, pivot, 3)
    assert narrow[2]["view_box"] is None


def test_hand_derived_bilinear_pixels_and_padding():
    image = torch.full((3, 1152, 1152), 114, dtype=torch.uint8)
    image[:, 414:738, 288:864] = 0
    image[0, 414:738, 289:864] = 80
    image[1, 415:738, 288:864] = 40
    result = magnify(image, (288, 414, 864, 738))
    assert result[0, 252, :4].tolist() == [0, 20, 60, 80]
    assert result[1, 252:256, 0].tolist() == [0, 10, 30, 40]
    assert result[2, 899, -1].item() == 0
    assert (result[:, :252] == 114).all() and (result[:, 900:] == 114).all()
    assert image[0, 252, 0].item() == 114
    triple = magnify(image, (384, 468, 768, 684))
    assert triple[:, 252, 0].tolist() == [80, 40, 0]
    with pytest.raises(ValueError, match="bounds"):
        magnify(image, (288, 200, 864, 524))


def test_gains_cannot_hide_losses_or_missing_observations():
    yes = dict(stage="positive", positive=2, up=1)
    down = dict(yes, up=0)
    no = dict(stage="no_center", positive=0, up=0)
    out = dict(no, stage="outside")
    before = dict(a=yes, b=yes, c=no, d=yes, e=no)
    after = dict(e=no, d=down, c=yes, b=no, a=out)
    assert paired_changes(before, after, "positive") == dict(
        kept=1, gained=1, lost_outside=1, lost_inside=1, neither=1
    )
    assert paired_changes(before, after, "up") == dict(
        kept=0, gained=1, lost_outside=1, lost_inside=2, neither=1
    )
    with pytest.raises(ValueError, match="denominator"):
        paired_changes(before, dict(after, extra=yes), "up")
    with pytest.raises(ValueError, match="observation"):
        paired_changes(before, dict(after, d=dict(yes, up=float("nan"))), "up")
    with pytest.raises(ValueError, match="Outside"):
        paired_changes(before, dict(after, d=dict(yes, stage="outside")), "positive")
