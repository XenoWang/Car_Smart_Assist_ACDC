"""Hand-enumerated native coordinates, mask edges, metadata and adjacency."""

import numpy as np
import pytest
from _boundary_labels import external_target, visible_extent, with_neighbors


def label():
    source = dict(id=81, category="motor", box2d=dict(x1=9.5, y1=20, x2=10.5, y2=720),
                  attributes=dict(occluded=False, truncated=True))
    indexed = dict(source_category="motor", source_id=81, class_id=3, box=[9.5, 20, 11.5, 720])
    return source, indexed


def test_closed_pixel_endpoints_and_unknown_are_not_rounded_or_imputed():
    source, indexed = label()
    target = external_target(source, indexed, 2)
    assert target["box"] == [9.5, 20, 11.5, 720]
    assert target["raw_id"] == 2 and target["source_id"] == 81
    assert target["occluded"] is False and target["truncated"] is True
    source.pop("attributes")
    source["box2d"] = dict(x1=1279, y1=0, x2=1279, y2=0)
    edge = external_target(source, dict(indexed, box=[1279, 0, 1280, 1]), 0)
    assert edge["occluded"] is None and edge["truncated"] is None


@pytest.mark.parametrize("bad", [
    dict(source_id=82), dict(source_category="motorcycle"), dict(class_id=6),
    dict(box=[9.5, 20, 10.5, 720]), dict(box=[9.5, 20, 12.5, 720]),
])
def test_mismatched_label_or_once_only_conversion(bad):
    source, indexed = label()
    with pytest.raises(ValueError, match="source label|endpoints"):
        external_target(source, indexed | bad, 0)


def test_flags_and_bounds_are_not_coerced():
    source, indexed = label()
    with pytest.raises(ValueError, match="flags"):
        external_target(dict(source, attributes={"occluded": "false"}), indexed, 0)
    source["box2d"]["y2"] = 721
    with pytest.raises(ValueError, match="Outside"):
        external_target(source, indexed, 0)


def test_mask_extent_uses_visible_pixels_and_exclusive_far_edges():
    mask = np.array([[0, 0, 1, 0], [0, 0, 0, 0], [0, 1, 0, 1]])
    assert visible_extent(mask) == ([1, 0, 4, 3], 3)
    assert visible_extent(np.array([[1]])) == ([0, 0, 1, 1], 1)
    with pytest.raises(ValueError, match="Empty"):
        visible_extent(mask * 0)
    with pytest.raises(ValueError, match="binary"):
        visible_extent(mask * 2)


def target(i, c, box):
    return dict(raw_id=i, class_id=c, box=box, occluded=None)


def test_multiple_neighbors_preserve_identity_and_do_not_assign_occlusion():
    items = [
        target(0, 6, [2, 1, 6, 5]), target(1, 3, [0, 2, 4, 6]),
        target(2, 3, [4, 3, 8, 5]), target(3, 3, [6, 2, 9, 5]),
        target(4, 4, [3, 1, 5, 2]), target(5, 5, [3, 4, 4, 5]),
    ]
    rider, first, second, touching, *_ = with_neighbors(items, 10, 6)
    assert rider["pair_ids"] == [1, 2] and rider["pair_count"] == 2
    # Intersections have areas 6 and 4. Fractions use each target, not IoU.
    assert rider["pair_fraction"] == 6 / 16 and second["pair_fraction"] == 4 / 8
    assert rider["other_classes"] == [4, 5] and rider["other_count"] == 2
    assert first["edge"] and not rider["edge"] and rider["occluded"] is None
    assert touching["pair_gap"] == 0 and touching["pair_count"] == 0
    assert "pair_count" not in items[0]


def test_absent_vs_separated_neighbor_and_duplicate_raw_ids():
    r = target(0, 6, [1, 1, 3, 3])
    assert with_neighbors([r], 10, 10)[0]["pair_gap"] is None
    m = target(1, 3, [6, 7, 9, 9])
    assert with_neighbors([r, m], 10, 10)[0]["pair_gap"] == 5
    with pytest.raises(ValueError, match="original annotations"):
        with_neighbors([r, r], 10, 10)
    with pytest.raises(ValueError, match="rectangle"):
        with_neighbors([r, dict(m, box=[5, 1, 5, 4])], 10, 10)
