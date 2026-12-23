"""Hand schedules, unequal exposures, matched gradients and window transitions."""

import pytest
from _night_zoom_frontload import ARMS, amplitudes, conflicts, equal_budget, supervision

from car_smart_assist.data.night_zoom_frontload import frontload_enabled


def enabled(index, start, width=515, last=1545):
    return frontload_enabled(
        batch_index=index,
        batches_per_pass=width,
        window_start=start,
        last_warmup_batch=last,
    )


def test_first_pass_ends_inside_open_window_but_release_waits_for_next_window():
    assert enabled(0, 0)
    assert [enabled(i, 514) for i in range(514, 520)] == [True] + [False] * 5
    assert not any(enabled(i, 1025) for i in range(1025, 1036))
    assert not any(enabled(i, 1531) for i in range(1531, 1547))
    assert enabled(1547, 1547) and enabled(2059, 2059)


def test_timing_comes_from_pass_length_and_live_window_including_no_warmup():
    # Three passes of two batches, last warmup batch 6, crossing window 5..7.
    starts = [0, 1, 1, 3, 3, 5, 5, 5, 8]
    assert [enabled(i, s, 2, 6) for i, s in enumerate(starts)] == [
        True, True, False, False, False, False, False, False, True,
    ]
    assert not enabled(7, 6, 2, 6)
    assert enabled(7, 7, 2, 6)
    assert all(enabled(i, 0, 2, -1) for i in range(5))


@pytest.mark.parametrize(
    "index,start,width,last",
    [
        (-1, 0, 1, 0),
        (True, 0, 2, 4),
        (0, 1, 2, 4),
        (0, -1, 2, 4),
        (0, False, 2, 4),
        (0, 0, 0, 4),
        (0, 0, 2.5, 4),
        (0, 0, 2, -2),
        (0, 0, 2, True),
    ],
)
def test_invalid_clock_must_fail_even_during_first_pass(index, start, width, last):
    with pytest.raises(ValueError):
        enabled(index, start, width, last)


def events():
    return [
        dict(
            image=image,
            segment=i,
            batch=10 * i + slot,
            crop=[384, 468, 768, 684],
            phase=("warmup", "warmup", "crossing", "steady")[i],
            always=image,
            rotating=image if i in (turn, 3) else None,
            frontload=image if i in (0, 3) else None,
        )
        for slot, (image, turn) in enumerate((("a", 2), ("b", 1)))
        for i in range(4)
    ]


def test_budget_matches_each_original_image_in_both_phases_and_is_order_independent():
    result = equal_budget(reversed(events()), {"a": 2, "b": 1})
    assert result == {
        "a": {"rotating": [20, 30], "frontload": [0, 30]},
        "b": {"rotating": [11, 31], "frontload": [1, 31]},
    }


@pytest.mark.parametrize("bad", ["swap", "duplicate", "crop", "pixel", "early", "missing"])
def test_totals_are_not_sufficient_to_certify_budget(bad):
    rows = events()
    if bad == "swap":
        rows[0]["frontload"], rows[1]["frontload"] = None, "a"
    elif bad == "duplicate":
        rows[1] = rows[0]
    elif bad == "crop":
        rows[3]["crop"] = [380, 468, 764, 684]
    elif bad == "pixel":
        rows[5]["rotating"] = "a"
    elif bad == "early":
        rows[7]["phase"] = "crossing"
    else:
        rows = rows[:4]
    with pytest.raises(ValueError):
        equal_budget(rows, {"a": 2, "b": 1})


def example(name, segment, flags, amounts=(0, 0, 0, 0, 0)):
    row = dict(image=name, raw_id=0, segment=segment, batch=10 * segment + 1)
    for a, bit, value in zip(ARMS, flags, amounts, strict=True):
        row[a] = dict(positive=1, up=int(bit), post_raise_l1=value)
    return row


def test_same_frequency_can_hide_both_directions_of_supervision_transfer():
    rows = [
        example("new", 0, "01001"),
        example("new", 1, "01010"),
        example("new", 2, "00000"),
        example("new", 3, "01111"),
        example("old", 0, "10110"),
        example("old", 1, "10101"),
    ]
    result = supervision(rows[::-1], "up")
    assert result["supported"] == dict(full=2, always=3, delayed=3, rotating=3, frontload=3)
    assert result["frequency"]["frontload"] == {1: 1, 2: 1}
    assert result["unique"] == 2 and result["exposures"] == 6
    pair = result["frontload_vs"]["rotating"]
    assert pair["lost"] == pair["gained"] == 2
    assert pair["earlier_first"] == pair["later_first"] == 1
    assert pair["more"] == pair["fewer"] == 0
    assert result["baseline"]["frontload"]["lost"] == 1
    assert result["baseline"]["always"]["never_recovered"] == 1
    assert supervision(rows, "positive")["additional_retained"]["frontload"] is None
    with pytest.raises(ValueError, match="Duplicate"):
        supervision([*rows, rows[0]], "up")


def test_clipped_mass_counts_existing_losses_and_uses_five_way_intersection():
    rows = [
        example("old", 0, "11111", (4, 6, 4, 4, 1)),
        example("new", 0, "01001", (0, 6, 0, 0, 6)),
        example("new", 1, "01010", (0, 2, 0, 2, 0)),
        example("tail", 0, "11111", (9, 18, 9, None, 18)),
    ]
    result = amplitudes(rows)
    assert result["common"] == 3 and result["excluded"] == 1
    assert result["post"] == dict(full=4, always=14, delayed=4, rotating=6, frontload=7)
    assert result["additional_retained"] == dict(delayed=0, rotating=0.2, frontload=0.3)
    assert result["existing_below_half"]["frontload"] == 1
    assert result["frontload_vs"]["rotating"]["difference"] == 1
    assert result["frontload_vs"]["rotating"]["lost_all"] == 0
    assert amplitudes(rows[-1:])["post"] is None
    rows[1]["frontload"]["post_raise_l1"] = float("nan")
    with pytest.raises(ValueError, match="gradient"):
        amplitudes(rows)


def test_conflict_intersection_excludes_missing_probe_and_pairs_equal_totals_by_start():
    def window(start, values):
        w = dict(start=start)
        for a, value in zip(ARMS, values, strict=True):
            probe = dict(status="ok", cosine=-0.1, projection=value)
            if value is None:
                probe = dict(status="absent")
            w[a] = dict(mixed=dict(source_conflicts={"stem.eligible": probe}))
        return w

    rows = [
        window(12, [-1, -3, -1, -1, -2]),
        window(15, [-1, -3, -1, -2, -1]),
        window(21, [-2, -3, -2, -2, -2]),
        window(25, [-2, None, -2, -1, -3]),
    ]
    result = conflicts(rows, "stem.eligible")
    assert result["common"] == 3
    assert result["frontload"]["strong"] == result["rotating"]["strong"] == 2
    assert result["vs_rotating"] == dict(new=[12], gone=[15], retained=[21])
    assert result["vs_always"]["gone"] == [15]
    with pytest.raises(ValueError, match="Duplicate"):
        conflicts([*rows, rows[0]], "stem.eligible")
