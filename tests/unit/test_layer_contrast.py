"""Analytic recording-level directional comparisons, with no data or model I/O."""

import json

import numpy as np
import pytest
from _layer_contrast import _assignments, _calibrate, _u, contrast


def row(source, image, idx=0, *, family=None, category=3):
    return dict(source=source, image=image, raw_id=idx, class_id=category,
                group=family if source == "acdc" and family else image,
                prefix=family or image)


def test_off_diagonal_statistic_preserves_negative_estimates_and_unequal_sizes():
    # Pure groups have within similarities of 1 each and cross similarity 0.
    # Splitting both directions evenly gives two zero within similarities and
    # cross similarity 1/2. Keeping self-products would incorrectly give zero.
    x = np.array([[1., 0], [1., 0], [0, 1.], [0, 1.]])
    choices = np.array([[0, 1], [0, 2], [2, 3], [1, 2]])
    np.testing.assert_allclose(_u(x, choices), [2, -1, 2, -1])
    # Two positive vs three negative unit vectors have squared distance 4.
    unequal = np.array([[1.], [1.], [-1.], [-1.], [-1.]])
    np.testing.assert_allclose(_u(unequal, choices[:1]), [4])
    with pytest.raises(ValueError, match="recordings"):
        _u(x, np.array([[0]]))


def test_targets_then_images_then_recordings_and_prefixes_have_fixed_weights():
    rows = [
        row("acdc", "a", family="family"), row("acdc", "a", 1, family="family"),
        row("acdc", "b", family="family"), row("acdc", "c"),
        row("bdd", "d", family="clip"), row("bdd", "e", family="clip"),
        row("bdd", "f"),
    ]
    # A group means (.5,.5) and (1,0). B means both (0,1).
    # Off-diagonal within similarities .5 and 1, cross .25, giving U=1.
    x = np.array([[4, 0], [2, 0], [0, 1], [1, 0], [0, 1], [0, 7], [0, 9]], np.float32)
    r = contrast(rows, {"unit": x, "duplicate": x.copy(), "zero": x * 0})
    json.dumps(r, allow_nan=False)
    c = r["classes"]["3"]
    assert (c["acdc_targets"], c["acdc_images"], c["acdc_groups"]) == (4, 3, 2)
    assert (c["bdd_targets"], c["bdd_images"], c["bdd_groups"]) == (3, 3, 2)
    assert c["layers"]["unit"]["u"] == pytest.approx(1)
    assert c["layers"]["unit"] == c["layers"]["duplicate"]
    assert c["layers"]["unit"]["p_adj"] == c["layers"]["unit"]["p"]
    z = c["layers"]["zero"]
    assert (z["zero_acdc"], z["zero_bdd"], z["u"]) == (4, 3, 0)
    assert z["degenerate"] and z["z"] is z["p"] is z["p_adj"] is None
    assert r["classes"]["6"]["layers"]["unit"]["u"] is None


def test_zero_targets_keep_their_weight_and_one_family_is_insufficient():
    rows = [row("acdc", "a"), row("acdc", "b"), row("bdd", "c"), row("bdd", "d")]
    # Within values 0, 1; cross = -1/2 (zero contributes to the denominator).
    x = np.array([[0.], [1.], [-1.], [-1.]])
    a = contrast(rows, {"x": x})["classes"]["3"]
    assert a["layers"]["x"]["zero_acdc"] == 1
    assert a["layers"]["x"]["u"] == pytest.approx(2)
    b = contrast(rows[1:], {"x": x[1:]})["classes"]["3"]
    assert b["acdc_groups"] == 1 and not b["supported"]
    assert b["first"] is b["max_z95"] is b["layers"]["x"]["u"] is None


def test_maximum_uses_synchronized_draws_and_strict_cutoff():
    # Equal null distributions. Each has one high draw, at different draw IDs.
    # Null maximum reaches the high value 2/20 times. Counting ties and the
    # observed split gives p=2/21, adjusted p=3/21. Equality must not flag.
    x = np.zeros((21, 3))
    x[0] = [1, 10, 0]
    x[1, 0] = 1
    x[2, 1] = 10
    limit, (a, b, degenerate) = _calibrate(x)
    assert a["z"] == pytest.approx(np.sqrt(19))
    assert a["z"] == pytest.approx(b["z"])
    assert limit == pytest.approx(a["z"])
    assert a["p"] == pytest.approx(2 / 21)
    assert b["p"] == pytest.approx(2 / 21)
    assert not a["exceeds"] and not b["exceeds"]
    assert degenerate["degenerate"] and degenerate["p_adj"] is None
    # Scale both layers identically to make equality of the tied maxima exact.
    x[:, 1] /= 10
    _, checked = _calibrate(x)
    assert checked[0]["p_adj"] == checked[1]["p_adj"] == pytest.approx(3 / 21)


def test_first_crossing_uses_graph_order_and_reproducible_class_specific_draws():
    rows = [row(src, f"{src}/{i}") for src in ("acdc", "bdd") for i in range(16)]
    x = np.array([[1.]] * 16 + [[-1.]] * 16)
    maps = {"initial": x * 0, "z_earlier": x, "a_later": np.hstack((x, x * 0))}
    report = contrast(rows, maps)
    assert report["seed"] == 42 and report["permutations"] == 999
    assert report["layer_order"] == ["initial", "z_earlier", "a_later"]
    c = report["classes"]["3"]
    assert c["first"] == "z_earlier" and c["layers"]["a_later"]["exceeds"]
    assert c["layers"]["z_earlier"]["p_adj"] <= .05
    assert contrast(rows[::-1], {k: v[::-1] for k, v in maps.items()}) == report
    draws = _assignments(19, 3)
    assert draws.shape == (1000, 3) and draws[0].tolist() == [0, 1, 2]
    assert np.all(np.diff(draws, axis=1) > 0) and draws.min() == 0 and draws.max() == 18


def test_duplicate_misaligned_nonfinite_and_mixed_origin_rejected():
    a = row("acdc", "a")
    maps = {"m": np.ones((2, 2))}
    with pytest.raises(ValueError, match="Repeated"):
        contrast([a, a], maps)
    with pytest.raises(ValueError, match="conflicting"):
        contrast([a, row("bdd", "a", 1)], maps)
    for x in (np.zeros((3, 2)), np.zeros((2, 0)), np.full((2, 2), np.inf), np.zeros(2)):
        with pytest.raises(ValueError, match="layer"):
            contrast([a, row("bdd", "b")], {"m": x})
