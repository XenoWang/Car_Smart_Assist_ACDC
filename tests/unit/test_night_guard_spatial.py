"""Small enumerated grids with signed, unscaled output derivatives."""

import json

import numpy as np
import pytest
from _night_guard_spatial import summarize


def test_signed_neighbors_are_class_specific_same_level_and_inclusive():
    # At stride 8, (44, 308) touches both signed anchors diagonally.
    # (40, 296) is closer but belongs to stride 16, and (68, 300) is
    # foreground of another class. The zero point emits no neighborhood.
    xy = [
        (36, 300), (52, 300), (44, 300), (44, 308), (28, 308),
        (60, 308), (44, 316), (40, 296), (68, 300), (144, 304),
    ]
    result = summarize(
        xy,
        [8] * 7 + [16, 8, 32],
        np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0], bool),
        [2, -4, 0, 1, 2, 4, 8, 16, 128, 32],
        {7: [32, 296, 56, 312]},
        {7: [0, 1, 2]},
        0.25,
    )
    row = result["all"]
    assert row["background"] == dict(count=6, pre=63, post=15.75, pre_mean=10.5, post_mean=2.625)
    for zone, count, mass in (
        ("inside", 1, 1),
        ("ring", 4, 30),
        ("other", 1, 32),
        ("near_down", 2, 3),
        ("near_up", 2, 5),
        ("both", 1, 1),
        ("neither", 3, 56),
        ("down", 1, 2),
        ("up", 1, 4),
        ("zero", 1, 0),
    ):
        assert row[zone]["count"] == count and row[zone]["pre"] == mass
        assert row["targets"]["7"][zone]["post"] == mass / 4
    assert result["8"]["neither"]["pre"] == 8
    assert result["16"]["neither"]["pre"] == 16
    assert result["32"]["other"]["pre"] == 32
    assert result["16"]["near_down"]["count"] == 0
    assert row["zero"]["post_mean"] == 0
    json.dumps(result, allow_nan=False)


def test_overlapping_boxes_use_union_before_assigning_the_outer_ring():
    # A contains 28, 36, 44; B contains 44, 52, 60. A boundary can be inside B.
    # Exactly one cell beyond either outer boundary belongs to the ring.
    xy = [(x, 300) for x in range(12, 85, 8)]
    row = summarize(
        xy,
        [8] * 10,
        [False] * 10,
        [1] * 10,
        {2: [20, 290, 52, 310], 9: [36, 290, 68, 310]},
        {2: [], 9: []},
        1,
    )["all"]
    assert [row[k]["count"] for k in ("inside", "ring", "other")] == [5, 4, 1]
    assert [t["inside"]["count"] for t in row["targets"].values()] == [3, 3]
    assert row["neither"]["pre"] == 10


def test_adjacent_different_owners_intersect_only_in_class_union():
    row = summarize(
        [(36, 300), (44, 300), (52, 300)],
        [8] * 3,
        [True, False, True],
        [3, 7, -5],
        {1: [32, 292, 49, 308], 7: [40, 292, 60, 308]},
        {1: [0], 7: [2]},
        1,
    )["8"]
    assert row["both"]["pre"] == 7
    assert all(t["both"]["count"] == 0 for t in row["targets"].values())
    assert row["targets"]["1"]["near_up"]["count"] == 0
    assert row["targets"]["7"]["near_down"]["count"] == 0


def test_padding_edges_and_absent_class_keep_totals_and_undefined_means():
    out = summarize(
        [(4, y) for y in (244, 252, 892, 900)],
        [8] * 4,
        [False] * 4,
        [1, 2, 4, 8],
        {},
        {},
        0.5,
    )
    row = out["all"]
    assert row["padding"]["pre"] == 9
    assert row["other"]["pre"] == row["content"]["pre"] == row["neither"]["pre"] == 6
    assert row["background"]["post"] == 7.5
    assert row["targets"] == {} and row["up"]["post_mean"] is None
    assert out["16"]["content"]["pre_mean"] is None


def test_zero_target_has_no_direction_and_radius_tracks_its_level():
    row = summarize(
        [(16, 304), (48, 336), (112, 304), (144, 304)],
        [32] * 4,
        [True, False, True, False],
        [2, 3, 0, 5],
        {2: [0, 284, 120, 322]},
        {2: [0, 2]},
        1,
    )["32"]
    assert row["near_down"]["pre"] == 3
    assert row["near_up"]["count"] == 0
    assert row["neither"]["pre"] == 5
    assert row["ring"]["pre"] == 8


def test_padding_is_excluded_even_beside_a_downward_positive():
    row = summarize(
        [(4, 244), (4, 252), (4, 260)],
        [8] * 3,
        [False, True, False],
        [5, 3, 7],
        {0: [0, 250, 8, 258]},
        {0: [1]},
        1,
    )["all"]
    assert row["near_down"]["pre"] == row["ring"]["pre"] == 7
    assert row["padding"]["pre"] == 5


@pytest.mark.parametrize(
    "change, reason",
    [
        (dict(strides=[4, 8]), "strides"),
        (dict(fg=[1, 0]), "boolean"),
        (dict(xy=[[4, 268]]), "Misaligned"),
        (dict(xy=[[4, 268], [np.nan, 268]]), "coordinate"),
        (dict(grad=[1, np.inf]), "gradient"),
        (dict(grad=[1, -1]), "background"),
        (dict(clip=np.nan), "clipping"),
        (dict(clip=0), "clipping"),
        (dict(clip=1.01), "clipping"),
        (dict(boxes={0: [0, 250, 0, 270]}), "box"),
        (dict(boxes={0: [0, 250, np.inf, 270]}), "box"),
        (dict(points={1: [0]}), "IDs"),
        (dict(points={0: [0, 0]}), "Duplicate"),
        (dict(points={0: [1]}), "anchor"),
        (dict(points={0: [-1]}), "anchor"),
        (dict(points={0: [2]}), "anchor"),
        (dict(points={0: [False]}), "anchor"),
        (dict(boxes={0: [4, 250, 16, 270]}), "anchor"),
        (dict(boxes={0: [0, 250, 16, 270], 2: [0, 250, 16, 270]}, points={0: [0], 2: [0]}), "Duplicate"),
    ],
)
def test_invalid_geometry_mask_gradient_or_owner_is_rejected(change, reason):
    data = dict(
        xy=[[4, 268], [12, 268]],
        strides=[8, 8],
        fg=[True, False],
        grad=[1, 3],
        boxes={0: [0, 250, 16, 270]},
        points={0: [0]},
        clip=0.5,
    )
    with pytest.raises(ValueError, match=reason):
        summarize(**(data | change))
