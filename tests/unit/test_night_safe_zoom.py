"""Independent geometry checks for the two paired magnifications."""

from itertools import product

import pytest
from _night_zoom import project

from car_smart_assist.data.night_safe_zoom import choose_safe_pivot


def annotation(box, category=0, area=25):
    return {"canvas": box, "category": category, "raw_area": area}


def enumerate_pivot(items):
    """Brute-force all windows, with no envelope or feasible-interval operations."""
    if not any(t["category"] in (0, 5) and t["raw_area"] < 64 for t in items):
        return None
    candidates = []
    for x, y in product(range(0, 1153, 6), range(0, 649, 6)):
        for scale in (2, 3):
            # Project the original corners around the pivot into output coordinates.
            cx, cy = x, y + 252
            for t in items:
                left, top, right, bottom = t["canvas"]
                a, b = cx + scale * (left - cx), cx + scale * (right - cx)
                u, v = cy + scale * (top - cy), cy + scale * (bottom - cy)
                if not (0 <= a < b <= 1152 and 252 <= u < v <= 900):
                    break
                if b - a <= 2 or v - u <= 2 or not 0.01 < (b - a) / (v - u) < 100:
                    break
            else:
                continue
            break
        else:
            candidates.append(((x - 576) ** 2 + (y - 324) ** 2, y, x))
    if not candidates:
        return None
    _, y, x = min(candidates)
    return x, y


@pytest.mark.parametrize("category", range(8))
def test_even_fully_outside_annotations_block_the_pair(category):
    # The 500px span fits at 2x but cannot fit in the 384px crop at 3x.
    boxes = [annotation((300, 540, 306, 546), 5), annotation((780, 500, 800, 550), category, 700)]
    assert choose_safe_pivot(boxes) == (None, "no_common_window")
    assert choose_safe_pivot(boxes[::-1]) == (None, "no_common_window")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ([(572, 572, 580, 580)], (576, 324)),
        ([(0, 252, 8, 260)], (0, 0)),
        ([(1144, 892, 1152, 900)], (1152, 648)),
        ([(160, 332, 166, 340), (534, 540, 544, 548)], (240, 120)),
        # Entire span fits in floating point, but the sole origin is off the 4px grid.
        ([(161, 332, 167, 340), (535, 540, 545, 548)], None),
        ([(572, 252, 578, 260), (572, 464, 578, 468.01)], None),
        ([(390.5, 470.25, 398, 481), (721, 510, 775.1, 522)], None),
    ],
)
def test_nearest_valid_pair_agrees_with_hand_geometry_and_exhaustive_search(raw, expected):
    items = [dict(annotation(box), raw_id=i, loaded_id=i) for i, box in enumerate(raw)]
    pivot, _ = choose_safe_pivot(items)
    assert pivot == expected
    assert pivot == enumerate_pivot(items)
    if pivot is not None:
        for factor in (2, 3):
            _, mapped = project(items, pivot, factor)
            assert [r["loaded_id"] for r in mapped] == list(range(len(raw)))
            assert [r["raw_id"] for r in mapped] == list(range(len(raw)))


def test_unfiltered_boxes_constrain_both_views():
    tiny = annotation((572, 572, 580, 580))
    # The second label is absent from the original loss. Its 2x width is exactly 2.
    other = dict(annotation((590, 560, 591, 580), 4), loaded_id=None)
    assert choose_safe_pivot([tiny, other]) == (None, "size_or_aspect")
    rescued = dict(other, canvas=(590, 560, 591.8, 580))
    pivot, _ = choose_safe_pivot([tiny, rescued])
    assert pivot == (576, 324)
    for factor in (2, 3):
        _, mapped = project([tiny, rescued], pivot, factor)
        assert mapped[1]["loaded_id"] == 1
    assert rescued["loaded_id"] is None


@pytest.mark.parametrize("box", [(500, 500, 502, 700), (500, 500, 700, 502)])
def test_aspect_limit_is_strict_even_for_other_classes(box):
    assert choose_safe_pivot([annotation((572, 572, 580, 580)), annotation(box, 3)]) == (
        None,
        "size_or_aspect",
    )


def test_no_selection_from_model_observations_or_nontrigger_classes():
    target = annotation((572, 572, 580, 580), category=5, area=64)
    assert choose_safe_pivot([]) == (None, "no_tiny")
    assert choose_safe_pivot([target]) == (None, "no_tiny")
    assert choose_safe_pivot([dict(target, category=7, raw_area=5)]) == (None, "no_tiny")
    for score in (0.0, 1.0):
        item = dict(target, raw_area=63.999, score=score, loaded_id=None)
        assert choose_safe_pivot([item]) == ((576, 324), "zoom")


@pytest.mark.parametrize(
    "bad",
    [
        {"category": 8},
        {"raw_area": float("nan")},
        {"canvas": (12, 251, 17, 260)},
        {"canvas": (12, 300, 12, 310)},
        {"canvas": (12, 300, float("inf"), 310)},
    ],
)
def test_invalid_geometry_never_silently_drops_a_label(bad):
    with pytest.raises(ValueError, match="Invalid original"):
        choose_safe_pivot([dict(annotation((572, 572, 580, 580)), **bad)])
