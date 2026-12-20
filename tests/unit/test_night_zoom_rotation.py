"""Rotation budget, window timing and measurement oracles for frozen replay."""

import pytest
from _night_zoom_rotation import ARMS, amplitudes, conflicts, supervision

from car_smart_assist.data.night_zoom_rotation import plan_rotation, rotation_slots


def box(category=0, side=6, x=570):
    return dict(
        category=category,
        raw_area=side * side / 1.44,
        canvas=(x, 570, x + side, 570 + side),
    )


def test_one_exposure_per_safe_image_balances_sources_and_tiny_combinations():
    # External: three car-only, one both, one person-only. Local starts on
    # pass 2, so resetting a counter at either a class or source change fails.
    inputs = [
        ("big", "local", [box(side=12)]),
        ("local-person", "local", [box(5)]),
        ("two", "external", [box(), box(x=590)]),
        ("local-car", "local", [box()]),
        ("mixed", "external", [box(), box(5, x=590)]),
        ("one-small", "external", [box(side=4)]),
        ("person", "external", [box(5)]),
        ("one", "external", [box()]),
        ("empty", "external", []),
        ("far-train", "local", [box(), box(7, x=8)]),
        ("too-short", "local", [box(), box(3, side=1)]),
    ]
    expected = {
        "two": 0,
        "one-small": 1,
        "one": 2,
        "mixed": 0,
        "person": 1,
        "local-car": 2,
        "local-person": 0,
    }
    assert plan_rotation(inputs) == expected
    assert plan_rotation(reversed(inputs)) == expected
    for image, _, _ in inputs:
        selected = [
            i
            for i in range(3)
            if rotation_slots(
                expected, [image], pass_index=i, window_start=i * 515, last_warmup_batch=1545
            )
        ]
        assert selected == ([expected[image]] if image in expected else [])


def test_duplicate_geometry_uses_stable_image_ids_even_when_input_order_changes():
    # First digest bytes of the UTF-8 IDs c, b and a are 2e, 3e and ca.
    tied = [(name, "local", [box(5)]) for name in ("a", "c", "b")]
    assert plan_rotation(tied) == plan_rotation(reversed(tied)) == {"c": 0, "b": 1, "a": 2}
    assert plan_rotation([("none", "local", [])]) == {}


@pytest.mark.parametrize(
    "rows",
    [
        [("same", "local", []), ("same", "external", [box()])],
        [("", "local", [box()])],
        [("s", "validation", [box()])],
        [("s", "external", [box(8)])],
    ],
)
def test_ambiguous_identity_or_invalid_original_labels_cannot_enter_plan(rows):
    with pytest.raises(ValueError):
        plan_rotation(rows)


def test_slot_selection_is_not_a_batch_switch_and_crossing_does_not_wrap():
    plan = {"a": 0, "b": 2, "c": 1}
    images = ["road", "b", "a", "fallback", "c"]

    def slots(index, start, boundary=1545):
        return rotation_slots(
            plan, images, pass_index=index, window_start=start, last_warmup_batch=boundary
        )

    assert slots(0, 0) == (2,)
    assert slots(1, 514) == (4,)  # new pass in a still-open accumulation window
    assert slots(2, 1531) == (1,)
    assert slots(3, 1531) == slots(3, 1545) == ()
    assert slots(3, 1547) == slots(3, 2059) == (1, 2, 4)
    assert slots(0, 0, -1) == slots(2, 8, 7) == (1, 2, 4)
    assert slots(2, 7, 7) == (1,)


@pytest.mark.parametrize(
    "value,segment,start,stop",
    [
        (3, 0, 1, 4),
        (-1, 0, 1, 4),
        (True, 0, 1, 4),
        (0, -1, 1, 4),
        (0, False, 1, 4),
        (0, 0, -1, 4),
        (0, 0, 1, -2),
    ],
)
def test_bad_dose_or_clock_is_rejected(value, segment, start, stop):
    with pytest.raises(ValueError):
        rotation_slots(
            {"a": value}, ["a"], pass_index=segment, window_start=start, last_warmup_batch=stop
        )


def sample(name, i, flags, amounts=(0, 0, 0, 0)):
    row = dict(image=name, raw_id=0, segment=i, batch=100 * i + 2)
    for arm, flag, amount in zip(ARMS, flags, amounts, strict=True):
        row[arm] = dict(up=int(flag), positive=2, post_raise_l1=amount)
    return row


def test_recovered_exposures_do_not_hide_existing_supervision_losses():
    rows = [
        sample("new", 0, "0100"),
        sample("new", 1, "0101"),
        sample("new", 2, "0100"),
        sample("new", 3, "0111"),
        sample("existing", 0, "1010"),
        sample("existing", 1, "1111"),
    ]
    result = supervision(rows, "up")
    assert result["exposures"] == 6 and result["unique"] == 2
    assert result["supported"] == dict(full=2, always=5, delayed=3, rotating=3)
    assert result["additional_retained"] == pytest.approx(1 / 3)
    assert result["frequency"]["rotating"] == {2: 1, 1: 1}
    pairs = result["rotating_vs"]
    assert result["baseline"]["always"] == dict(retained=1, lost=1, gained=4, never_recovered=0)
    assert result["baseline"]["delayed"]["lost"] == 0
    assert (pairs["full"]["lost"], pairs["full"]["gained"]) == (1, 2)
    assert pairs["always"]["lost"] == 2 and pairs["always"]["later_first"] == 1
    assert pairs["full"]["never_recovered"] == 0 and pairs["delayed"]["earlier_first"] == 1
    assert supervision(rows, "positive")["additional_retained"] is None
    with pytest.raises(ValueError, match="Repeated"):
        supervision([rows[0], rows[0]], "up")


def test_clipped_totals_use_common_support_and_keep_losses_per_annotation():
    rows = [
        sample("old", 0, "1100", (4, 6, 0, 0)),
        sample("old", 1, "1111", (2, 2, 2, 3)),
        sample("new", 0, "0101", (0, 6, 0, 5)),
        sample("lost", 0, "1100", (1, 1, 0, 0)),
        sample("partial", 0, "1111", (50, 80, None, 60)),
    ]
    result = amplitudes(rows)
    assert (result["common"], result["excluded"]) == (4, 1)
    assert result["post"] == dict(full=7, always=15, delayed=2, rotating=8)
    assert result["existing_post"] == dict(full=7, always=9, delayed=2, rotating=3)
    assert result["existing_below_half"] == dict(always=0, delayed=2, rotating=1)
    assert result["additional_retained"] == 0.125
    assert result["rotating_vs"]["always"]["below_half"] == 2
    assert result["rotating_vs"]["full"]["below_half"] == 1  # exactly half is retained
    assert result["rotating_vs"]["full"]["lost_all"] == 1
    assert amplitudes(rows[-1:])["post"] is None
    assert amplitudes(rows[1:2])["additional_retained"] is None
    rows[0]["always"]["post_raise_l1"] = float("nan")
    with pytest.raises(ValueError):
        amplitudes(rows)


def test_conflicts_pair_window_identity_and_exclude_a_missing_control():
    def window(start, projections):
        w = dict(start=start)
        for a, v in zip(ARMS, projections, strict=True):
            probe = dict(status="ok", projection=v, cosine=-0.5) if v is not None else dict(status="zero")
            w[a] = dict(mixed=dict(source_conflicts={"stem.eligible": probe}))
        return w

    result = conflicts(
        [
            window(0, [-1, -2, -1, -1]),
            window(1, [-1, -1, -1, -2]),
            window(2, [-3, -2, None, -2]),
            window(4, [-2, -2, -2, -2]),
        ],
        "stem.eligible",
    )
    assert result["common"] == 3
    assert result["always"]["strong"] == result["rotating"]["strong"] == 2
    assert result["vs_always"] == dict(new=[1], gone=[0], retained=[4])
    assert result["delayed"]["statuses"] == {"ok": 3, "zero": 1}
    with pytest.raises(ValueError, match="Duplicate"):
        conflicts([window(1, [-1, -1, -1, -2])] * 2, "stem.eligible")
