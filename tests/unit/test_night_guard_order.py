"""Hand cases for the three-arm cross-order comparison. No model or training data required."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from _night_guard_gradient import validate_dose
from _night_guard_order import (
    ORDER_KEYS,
    PRIMARY,
    align_reference,
    background_sum,
    concentration,
    fresh_orders,
    local_background,
    match_slots,
    order_summary,
    raw_comparison,
    same_view_signals,
    validate_windows,
    view_schedule,
)
from _night_triple_views import ARMS, PAIRS, gate, pair_name
from _night_zoom_order import HISTORY, NEW


def test_anchor_cannot_enter_fresh_orders_or_replace_a_missing_one():
    assert fresh_orders([[43, 44, 42, 42], [44, 42, 43, 42]]) == NEW
    for bad in ((HISTORY, NEW[1]), NEW[:1], NEW[::-1], (NEW[1], NEW[1])):
        with pytest.raises(ValueError):
            fresh_orders(bad)


@pytest.mark.parametrize("seq", NEW)
def test_six_clocks_follow_pass_index_not_the_first_occurrence_of_a_seed(seq):
    for index, first, phase, on in (
        (514, 514, "warmup", True), (515, 514, "warmup", False),
        (1030, 1025, "warmup", False), (1546, 1531, "crossing", False),
        (1547, 1547, "steady", True),
    ):
        clocks = [SimpleNamespace(next_index=index, start=first) for _ in range(6)]
        seg = index // 515
        assert gate(clocks, index, seg, seq[seg], (first, None, phase), sequence=seq) is on
    with pytest.raises(ValueError, match="pass identity"):
        gate(clocks, 1547, 3, 43, (1547, None, "steady"), sequence=seq)


def views(seq, shifted=False):
    samples = []
    for seg, seed in enumerate(seq):
        for i, images in enumerate((["B", "road"], ["A"]) if shifted else (["A", "B"], ["road"])):
            on = seg in (0, 3)
            night = {j: im for j, im in enumerate(images) if im != "road"}
            t = dict(
                items=images, index=seg*2+i, segment=seg, seed=seed, window_start=seg*2,
                phase="steady" if seg == 3 else "warmup", enabled=on, night_slots=len(night),
                fingerprints=["input-"+im for im in images],
                road=[im == "road" for im in images], extra=[im == "B" for im in images],
            )
            for arm, mag in zip(ARMS, (1.5, 1, 1.25), strict=True):
                t[arm] = dict(enabled=on, views={
                    str(j): dict(scale=mag if on else 1, offset=[0, 0],
                                 pixel_sha256=im+str(mag if on else 1))
                    for j, im in night.items()
                })
            samples.append(t)
    return samples


def test_per_image_match_retains_batch_width_and_adjacent_seed_42_exposures():
    anchor = view_schedule(HISTORY, views(HISTORY), width=2, release=6)
    traces = views(NEW[0], shifted=True)
    new = view_schedule(NEW[0], traces, width=2, release=6)
    images = match_slots(anchor, new)
    assert len(images) == 8
    assert sum(t["changed_size"] for t in images) == 4
    assert new["A", 2]["batch"] == 5 and new["A", 3]["batch"] == 7
    assert new["A", 2]["views"][ARMS[2]][0] == 1
    assert new["A", 3]["views"][ARMS[2]][0] == 1.25
    expected = {}
    for im in ("A", "B"):
        expected[im] = dict(input_sha256="input-"+im, whole=dict(
            scale=1, offset=[0, 0], pixel_sha256=im+"1"))
        for arm, mag in zip(ARMS, (1.5, 1, 1.25), strict=True):
            expected[im][arm] = dict(scale=mag, offset=[0, 0], pixel_sha256=im+str(mag))
    dose = validate_dose(traces, expected, arms=ARMS, sequence=NEW[0])
    assert dose[ARMS[2]] == [2, 0, 0, 2] and dose[ARMS[1]] == [0]*4
    with pytest.raises(ValueError, match="pass identity"):
        validate_dose(traces, expected, arms=ARMS)


@pytest.mark.parametrize("field", ["source", "origin", "hash", "offset", "missing"])
def test_matching_rejects_same_counts_with_wrong_identity_or_view(field):
    ref = view_schedule(HISTORY, views(HISTORY), width=2, release=6)
    current = view_schedule(NEW[1], views(NEW[1], shifted=True), width=2, release=6)
    item = current["A", 0]
    if field == "source":
        item["extra"] = True
    elif field == "origin":
        item["input_sha256"] = "input-B"
    elif field == "hash":
        item["views"][ARMS[2]][2] = "other"
    elif field == "offset":
        item["views"][ARMS[2]][1][0] = 1
    else:
        del current["A", 0]
    with pytest.raises(ValueError, match="Changed"):
        match_slots(ref, current)


def test_repeated_night_image_cannot_be_hidden_by_aggregate_counts():
    data = views(NEW[0])
    data[0]["items"] = ["A", "A"]
    with pytest.raises(ValueError, match="Repeated"):
        view_schedule(NEW[0], data, width=2, release=6)


def test_historical_masks_use_the_correct_permutation_and_never_copy_strengths():
    fixed = dict(positive=[1]*4, up=[0]*4, post_raise_l1=[99.]*4)
    ordered = dict(positive=[1, 0, 0, 1], up=[1, 0, 0, 1], post_raise_l1=[21.]*4)
    item = dict(image="frame", raw_id=5, category=0, raw_area=10, source="local",
                batches=[3, 700, 1050, 1548], full=fixed, frontload=fixed)
    reference = {("frame", 5): item}
    changed = dict(item, batches=[8, 621, 1177, 1548], frontload=ordered)
    matched = align_reference(reference, [changed])["frame", 5]
    assert matched["batches"] == [8, 621, 1177, 1548]
    assert matched["full"]["up"] == [0]*4 and matched["frontload"]["up"] == [1, 0, 0, 1]
    assert all(set(matched[k]) == {"positive", "up"} for k in ("full", "frontload"))
    assert item["batches"][0] == 3
    with pytest.raises(ValueError, match="pass boundaries"):
        align_reference(reference, [dict(changed, batches=[8, 621, 1548, 1177])])
    with pytest.raises(ValueError, match="membership"):
        align_reference({("frame", 5): dict(item, full=ordered)}, [changed])


def test_trajectory_checks_original_id_pass_and_actual_slot():
    slots = view_schedule(NEW[0], views(NEW[0], shifted=True), width=2, release=6)
    records = [
        dict(image="A", raw_id=3, segment=i, slot=0, batch=2*i+1,
             **{a: dict(post=i+1, positive=1) for a in ARMS})
        for i in range(4)
    ]
    keys = {("A", 3)}
    series = same_view_signals(records, slots, keys)
    assert series[("A", 3), 3]["size"] == 1
    assert series[("A", 3), 2][ARMS[0]]["post"] == 3
    with pytest.raises(ValueError, match="Incomplete"):
        same_view_signals(records[:-1], slots, keys)
    with pytest.raises(ValueError, match="Misplaced"):
        same_view_signals([*records[:3], dict(records[3], slot=1)], slots, keys)


def test_concentration_handles_cancellation_sign_and_removing_a_whole_window():
    data = [(0, 2., 6.), (3, 4., 1.), (9, 1., 2.), (11, None, 999.)]
    values = concentration(data)
    assert (values["total"], values["common"], values["excluded"]) == (4, 3, 1)
    assert (values["net"], values["absolute"], values["positive"], values["negative"]) == (2, 8, 5, 3)
    assert values["peak"] == dict(start=0, delta=4, absolute_share=.5, signed_share=2)
    assert values["positive_peak"] == dict(start=0, delta=4, share=.8)
    assert values["without_peak"] == dict(before=5, after=3, net=-2, relative=-.4)
    reversed_sign = concentration([(0, 7, 2), (1, 0, 3)])
    assert reversed_sign["peak"]["delta"] == -5
    assert reversed_sign["positive_peak"]["start"] == 1
    assert reversed_sign["without_peak"]["relative"] is None


def test_zero_net_tied_peaks_and_absent_measurement_are_separate():
    balance = concentration([(10, 3, 2), (4, 1, 2)])
    assert balance["net"] == 0 and balance["absolute"] == 2
    assert balance["peak"]["start"] == 4 and balance["peak"]["signed_share"] is None
    unchanged = concentration([(2, 1, 1)])
    assert unchanged["peak"] is None and unchanged["net"] == 0
    assert concentration([(7, 0, 1)])["without_peak"] is None
    assert concentration([(1, 2, None)])["net"] is None
    assert concentration([])["common"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        concentration([(2, 1, 2), (2, 2, 3)])
    with pytest.raises(ValueError, match="Invalid"):
        concentration([(2, float("nan"), 3)])


def test_order_summary_reports_missing_or_reversed_effects_without_pooled_bias():
    changes = dict(zip(ORDER_KEYS, (.2, -.05, .1), strict=True))
    values = order_summary(changes)
    assert values["increase"] == 2 and values["decrease"] == 1
    assert values["median"] == .1 and not values["positive_all"]
    changes[ORDER_KEYS[1]] = None
    values = order_summary(changes)
    assert values["missing"] == 1 and not values["positive_all"]
    assert order_summary(dict.fromkeys(ORDER_KEYS, None))["median"] is None
    assert order_summary(dict.fromkeys(ORDER_KEYS, -.5))["negative_all"]
    assert raw_comparison({"x": 0}, {"x": 3}, "x")["relative"] is None
    del changes[ORDER_KEYS[0]]
    with pytest.raises(ValueError, match="Incomplete"):
        order_summary(changes)


def test_changed_local_background_uses_pair_specific_slots_and_own_window_factor():
    def signal(slot, src, n, strength):
        return dict(slot=slot, source=src,
                    values={"car": {"content": dict(count=n, l1=strength)}})
    changed = {pair_name(a, b): [0, 1] for a, b in PAIRS}
    changed[PRIMARY] = [0]
    t = dict(index=8, phase="warmup", items=["local", "ext"], different=changed)
    w = dict(start=8, phase="warmup")
    for a, factor in zip(ARMS, (1, .5, .25), strict=True):
        t[a] = dict(background_zones=[signal(1, "external", 90, 91), signal(0, "local", 10, 4)])
        w[a] = dict(mixed=dict(status="ok", factor=factor))
    data = local_background(t, w, PRIMARY)
    assert len(data) == 1 and data[0]["image"] == "local"
    result = background_sum(data, "content", "car")
    assert [result[a]["post"] for a in ARMS] == [4, 2, 1]
    assert result[ARMS[2]]["per_million"] == 100000
    larger = deepcopy(t)
    for a in ARMS:
        larger[a]["background_zones"][1] = signal(0, "local", 30, 8)
    pair = data + local_background(larger, w, PRIMARY)
    assert background_sum(pair, "content")[ARMS[2]]["per_million"] == 75000
    w[ARMS[0]]["mixed"]["status"] = "overflow"
    bad = local_background(t, w, PRIMARY)
    assert background_sum(bad, "content")[ARMS[2]]["post"] is None
    assert background_sum(data + bad, "content")["common"] == 1


def test_window_validation_checks_membership_not_only_spans():
    empty = {pair_name(a, b): [] for a, b in PAIRS}
    traces = [dict(index=0, window_start=0, phase="warmup", road=[True], extra=[False],
                   different=empty), dict(index=1, phase="tail")]
    window = dict(start=0, end=0, phase="warmup", road=1, extra_slots=0, different=empty)
    validate_windows(traces, [window], 1)
    with pytest.raises(ValueError, match="population"):
        validate_windows(traces, [dict(window, extra_slots=1)], 1)
    with pytest.raises(ValueError, match="changed view"):
        validate_windows(traces, [dict(window, different={**empty, PRIMARY: [0]})], 1)
    with pytest.raises(ValueError, match="tail"):
        validate_windows(traces, [dict(window, end=1)], 1)
