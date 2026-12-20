"""Hand-calculated boundary, dose, window, and denominator checks."""

import pytest
from _night_zoom_delay import ARMS, conflict_pairs, paired_amplitudes, paired_exposures

from car_smart_assist.data.night_zoom_schedule import zoom_enabled


@pytest.mark.parametrize("start", [0, 513, 1531, 1545, 1546, 1547, 2059])
def test_constant_arms_never_switch(start):
    assert not zoom_enabled("full", window_start=start, last_warmup_batch=1545)
    assert zoom_enabled("always", window_start=start, last_warmup_batch=1545)


def test_crossing_window_stays_whole_even_with_an_eligible_final_slot():
    # Includes the first two batches of a new pass. Simulate eligible images in both.
    starts = [1531] * 16 + [1547] * 16
    gates = [
        zoom_enabled("delayed", window_start=s, last_warmup_batch=1545) for s in starts
    ]
    assert gates == [False] * 16 + [True] * 16
    slots = {1544, 1545, 1546, 1547, 1550}
    assert [i for i, on in enumerate(gates, 1531) if i in slots and on] == [1547, 1550]


def test_no_warmup_and_exact_nonstandard_boundary():
    assert zoom_enabled("delayed", window_start=0, last_warmup_batch=-1)
    assert not zoom_enabled("delayed", window_start=22, last_warmup_batch=22)
    assert zoom_enabled("delayed", window_start=23, last_warmup_batch=22)
    assert zoom_enabled("delayed", window_start=2059, last_warmup_batch=1545)


@pytest.mark.parametrize(
    ("arm", "start", "last"),
    [
        ("other", 1, 2),
        ("full", -1, 2),
        ("always", 1, -2),
        ("delayed", 2.5, 1),
        ("delayed", True, 4),
        ("delayed", 3, False),
    ],
)
def test_reject_invalid_clocks_and_unknown_arm(arm, start, last):
    with pytest.raises(ValueError):
        zoom_enabled(arm, window_start=start, last_warmup_batch=last)


def exposure(image, segment, flags, mass=(0.0, 0.0, 0.0)):
    row = dict(image=image, raw_id=0, segment=segment, batch=segment * 515 + 7)
    for a, value, signal in zip(ARMS, flags, mass, strict=True):
        row[a] = dict(positive=int(value), post_raise_l1=signal)
    return row


def test_a_late_hit_is_not_four_exposures_and_images_keep_separate_ids():
    rows = [exposure("a", i, "010") for i in range(3)]
    rows.extend([exposure("a", 3, "011"), exposure("b", 0, "000")])
    stats = paired_exposures(rows[::-1], "positive")
    assert (stats["unique"], stats["exposures"]) == (2, 5)
    assert stats["supported"] == {"full": 0, "always": 4, "delayed": 1}
    assert stats["ever"] == {"full": 0, "always": 1, "delayed": 1}
    assert stats["frequency"]["delayed"] == {0: 1, 1: 1}
    assert stats["additional_retained"] == 0.25
    assert stats["delayed_vs"]["always"]["later_first"] == 1
    assert stats["delayed_vs"]["always"]["lost"] == 3
    assert stats["delayed_vs"]["always"]["never_recovered"] == 0


def test_loss_and_gain_do_not_cancel_or_create_a_zero_denominator_gain():
    rows = [exposure("a", 0, "110"), exposure("b", 0, "001")]
    value = paired_exposures(rows, "positive")
    assert value["additional_retained"] is None
    for ref in ("full", "always"):
        assert value["delayed_vs"][ref]["lost"] == value["delayed_vs"][ref]["gained"] == 1
        assert value["delayed_vs"][ref]["never_recovered"] == 1
    with pytest.raises(ValueError, match="Repeated"):
        paired_exposures([rows[0], rows[0]], "positive")
    rows[0]["delayed"]["positive"] = float("nan")
    with pytest.raises(ValueError, match="invalid"):
        paired_exposures(rows, "positive")


def test_clipped_signal_excludes_tail_and_preserves_measured_zero():
    rows = [
        exposure("a", 0, "111", (1, 5, 0)),
        exposure("b", 0, "111", (2, 3, 4)),
        exposure("c", 0, "111", (12, 8, None)),
    ]
    result = paired_amplitudes(rows)
    assert (result["common"], result["excluded"]) == (2, 1)
    assert result["post"] == {"full": 3, "always": 8, "delayed": 4}
    assert result["relative_to_always"] == 0.5
    assert result["additional_retained"] == 0.2
    assert paired_amplitudes(rows[2:])["post"] is None
    assert paired_amplitudes([exposure("a", 0, "000")])["relative_to_always"] is None
    with pytest.raises(ValueError, match="amplitude"):
        paired_amplitudes([exposure("a", 0, "111", (0, 1, float("inf")))])


def test_conflict_threshold_and_common_support_are_paired_by_window():
    def window(projections):
        result = {}
        for arm, projection in zip(ARMS, projections, strict=True):
            v = dict(status="ok", projection=projection, cosine=-0.5)
            if projection is None:
                v = {"status": "zero"}
            result[arm] = {"mixed": {"source_conflicts": {"stem.eligible": v}}}
        return result

    stats = conflict_pairs(
        [window([-1, -2, -1]), window([-2, -0.2, -2]), window([-3, None, -3])],
        "stem.eligible",
    )
    assert stats["total"] == 3 and stats["common"] == 2
    assert stats["delayed"]["negative"] == 2 and stats["delayed"]["strong"] == 1
    assert stats["always"]["statuses"]["zero"] == 1
    assert stats["vs_always"] == {"new": 1, "gone": 1}
    assert stats["vs_full"] == {"new": 0, "gone": 0}
