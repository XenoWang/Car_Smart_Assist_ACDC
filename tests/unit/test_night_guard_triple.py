"""Independent examples for three-arm timing, precision, common windows and collateral costs."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from _night_guard_gradient import attach_windows, paired_history, validate_dose
from _night_guard_triple import (
    background,
    classify_effect,
    clipping,
    conflicts,
    precision_events,
    road,
    supervision,
)
from _night_triple_views import (
    ARMS,
    FALLBACK as F,
    GUARD as G,
    ORDER,
    PAIRS,
    STEPPED as S,
    differences,
    gate,
    make_three,
    pair_name,
)

GS = pair_name(G, S)
FG = pair_name(F, G)
FS = pair_name(F, S)


def test_three_distinct_views_from_one_whole_batch_and_untouched_road_slot():
    # Full view contains (100,572). At 1.5x the y range is (567.75,571.5),
    # but at 1.25x (4,572) is strictly inside. The far train rules out 2x.
    raw = [
        dict(raw_id=0, loaded_id=0, category=0, canvas=(99.5, 570.5, 103, 573), raw_area=6.1),
        dict(raw_id=1, loaded_id=1, category=7, canvas=(746, 550, 756, 560), raw_area=69.4),
    ]
    img = torch.zeros((2, 3, 1152, 1152), dtype=torch.uint8)
    img[0, :, 571:573, 100:103] = 255
    img[1] = 7
    batch = dict(img=img, batch_idx=torch.tensor([0., 0., 1.]),
                 cls=torch.tensor([[0.], [7.], [8.]]),
                 bboxes=torch.tensor([[101.25, 571.75, 3.5, 2.5], [751, 555, 10, 10],
                                      [300, 600, 40, 20]])/1152)
    active = {0: dict(raw=raw)}
    views = make_three(batch, active, True)
    assert [views[a][2]["0"]["scale"] for a in ARMS] == [1.5, 1, 1.25]
    assert len({views[a][2]["0"]["pixel_sha256"] for a in ARMS}) == 3
    assert views[F][1][0]["raw"][0]["view_box"] == (.25, 567.75, 5.5, 571.5)
    assert views[S][1][0]["raw"][0]["view_box"] == (.375, 569.125, 4.75, 572.25)
    assert views[G][2]["0"]["lost"] == views[S][2]["0"]["lost"] == [0]
    assert [v["reason"] for v in views[S][2]["0"]["attempts"]] == [
        "no_common_window", "no_window", "lost_centers", "zoom"
    ]
    for data, entries, _ in views.values():
        assert torch.equal(data["img"][1], img[1])
        assert torch.equal(data["bboxes"][-1], batch["bboxes"][-1])
        assert entries[0]["pivot"] is not None
    views[S][0]["img"].zero_()
    views[S][0]["batch_idx"].add_(2)
    for a in (F, G):
        assert views[a][0]["batch_idx"].tolist() == [0, 0, 1]
        assert torch.equal(views[a][0]["img"][1], img[1])
    assert torch.equal(img, views[G][0]["img"])
    for data, _, meta in make_three(batch, active, False).values():
        assert meta["0"]["scale"] == 1
        assert all(torch.equal(value, data[k]) for k, value in batch.items())


@pytest.mark.parametrize("index,first,phase,expected", [
    (514, 514, "warmup", True), (515, 514, "warmup", False),
    (1545, 1531, "crossing", False), (1546, 1531, "crossing", False),
    (1547, 1547, "steady", True), (2059, 2059, "tail", True),
])
def test_gate_reads_the_live_six_paths(index, first, phase, expected):
    clocks = [SimpleNamespace(start=first, next_index=index) for _ in range(6)]
    seg = index // 515
    args = (index, seg, ORDER[seg], (first, None, phase))
    assert gate(clocks, *args) is expected
    clocks[-1].next_index -= 1
    with pytest.raises(ValueError, match="accumulation"):
        gate(clocks, *args)


def test_differences_keep_all_pairs_and_detect_same_count_wrong_crop():
    whole = dict(scale=1, offset=[0, 0], pixel_sha256="original")
    crop = dict(scale=1.25, offset=[144, 81], pixel_sha256="low")
    other = dict(scale=1.5, offset=[394, 162], pixel_sha256="higher")
    views = {F: {"0": other, "3": crop}, G: {"0": whole, "3": whole},
             S: {"0": crop, "3": whole}}
    assert differences(views) == {FG: [0, 3], FS: [0, 3], GS: [0]}
    expected = {"a": {F: other, G: whole, S: crop, "whole": whole, "input_sha256": "in"}}
    traces = []
    for seg, seed in enumerate(ORDER):
        on = seg in (0, 3)
        t = dict(items=["a"], segment=seg, seed=seed, fingerprints=["in"],
                 phase="steady" if seg == 3 else "warmup")
        for arm in ARMS:
            t[arm] = dict(enabled=on, views={"0": views[arm]["0"] if on else whole})
        traces.append(t)
    assert validate_dose(traces, expected, arms=ARMS) == {
        F: [1, 0, 0, 1], G: [0, 0, 0, 0], S: [1, 0, 0, 1]
    }
    traces[3][S]["views"]["0"] = dict(crop, offset=[145, 81])
    with pytest.raises(ValueError, match="Wrong view"):
        validate_dose(traces, expected, arms=ARMS)


def test_precision_events_distinguish_target_roundoff_from_zero_derivative():
    points = [
        dict(prob=2**-29, soft=2**-26, bce=0., grad=0.),
        dict(prob=.5, soft=.75, bce=.75, grad=-.125),
        dict(prob=.49996, soft=.49994, bce=.5, grad=-.00002),
        dict(prob=.125, soft=.125, bce=.125, grad=0.),
        dict(prob=.25, soft=.25001, bce=.25, grad=0.),
    ]
    assert precision_events(points) == dict(
        rounded=1, cast_lost_up=2, cast_gained_up=1, grad_zero=3, up=2
    )
    with pytest.raises(ValueError, match="positive observation"):
        precision_events([dict(prob=.5, soft=0., bce=0., grad=1.)])


def row(i, a, b, c):
    def value(v):
        hit = int(v > 0)
        return dict(positive=hit, up=hit, assigned=hit, raise_l1=v, lower_l1=0,
                    loc_sq=v*v, mass=hit*.5, stage="positive" if hit else "unassigned")
    return dict(image="A", raw_id=0, segment=i, batch=i, phase="warmup", source="local",
                category=5, raw_area=16.25, **{F: value(a), G: value(b), S: value(c)})


def window(i, f, g, s):
    def stream(factor):
        if factor is None:
            return dict(status="overflow", scale=32, bad_probe=False)
        return dict(factor=factor, status="ok", norm=10/factor, scale=32, bad_probe=False)
    w = dict(start=i, end=i, phase="warmup", road=1, extra_slots=1)
    for a, v in zip(ARMS, (f, g, s), strict=True):
        w[a] = dict(mixed=stream(v), original=stream(1))
    return w


def old_identity():
    positive = dict(positive=[1, 1, 1, 1], up=[1, 1, 1, 1])
    return {("A", 0): dict(batches=[0, 1, 2, 3], category=5, source="local", raw_area=16.25,
                           full=positive, frontload=positive)}


def test_balanced_up_counts_can_hide_a_new_loss_and_a_different_clip_effect():
    rows = [row(0, 0, 4, 0), row(1, 0, 0, 4), row(2, 1, 1, 1), row(3, 1, 1, 1)]
    wins = [window(0, .5, .5, .5), window(1, 1, 1, 1),
            window(2, 1, 1, .25), window(3, 1, 1, .75)]
    attach_windows(rows, wins, arms=ARMS)
    [h] = paired_history(rows[::-1], old_identity(), arms=ARMS)
    assert [h[a]["cumulative"] for a in ARMS] == [2, 4, 5]
    out = supervision(rows)
    assert [out[a]["up_exposures"] for a in ARMS] == [2, 3, 3]
    assert out["pairs"][GS]["delta"] == dict(post=1, pre_effect=2, clip_effect=-1)
    assert out["pairs"][FS]["delta"]["post"] == 3
    moved = out["pairs"][GS]["transfers"]["up"]
    assert moved["lost"] == moved["gained"] == 1
    assert moved["lost_unique"] == moved["gained_unique"] == 0
    assert out[S]["existing"]["full"]["positive"]["lost"] == 1
    with pytest.raises(ValueError, match="Repeated exposure"):
        supervision([*rows, rows[1]])


def test_invalid_fourth_arm_window_excludes_it_even_in_the_fifth_sixth_comparison():
    rows = [row(i, 1, 2, 4) for i in range(4)]
    rows[-1]["phase"] = "tail"
    wins = [window(0, None, .5, 1), window(1, 1, .25, .5), window(2, .5, .5, None)]
    attach_windows(rows, wins, arms=ARMS)
    [h] = paired_history(rows, old_identity(), arms=ARMS)
    assert all(h[a]["cumulative"] is None for a in ARMS)
    out = supervision(rows)
    assert out["common"] == 1 and out["excluded"] == 3
    assert [out[a]["post"] for a in ARMS] == [1, .5, 2]
    assert out[G]["own_post"] == 2.5
    assert out["pairs"][GS]["complete"] == 0
    assert supervision(rows[-1:])["pairs"][GS]["delta"] is None
    report = clipping(wins)
    assert report["mixed"]["common"] == 1 and report["original"]["common"] == 3
    assert report["mixed"]["pairs"][GS] == dict(smaller=[], larger=[1])


def test_slot_batch_window_partition_and_actual_background_per_million():
    first = window(0, 1, .5, .25)
    first.update(end=1, different={GS: [0], FG: [], FS: [0]})
    held = window(2, None, 1, 1)
    held.update(different={GS: [], FG: [], FS: []})
    traces = []
    for i in range(3):
        t = dict(different={GS: [0] if not i else [], FG: [], FS: [0] if not i else []})
        for a in ARMS:
            zones = [dict(slot=j, source="external", values={
                "person": {"content": dict(count=4, zeros=1, l1=2)}
            }) for j in range(2)]
            t[a] = dict(background_zones=zones)
        traces.append(t)
    assert classify_effect(traces[0], 0, first, GS) == "view"
    assert classify_effect(traces[0], 1, first, GS) == "other_slot"
    assert classify_effect(traces[1], 0, first, GS) == "other_batch"
    assert classify_effect(traces[0], 0, first, FG) == "other_window"
    report = background([first, held], traces)
    assert report["common_windows"] == report["excluded"] == 1
    entry = report["groups"]["warmup.all.external.person.content."+S]
    assert (entry["count"], entry["zeros"], entry["post"]) == (16, 4, 2)
    assert entry["post_per_million"] == 125000
    assert report["groups"]["warmup.other_batch.external.person.content."+G]["post"] == 2


def test_road_ratio_improves_while_absolute_signal_falls_and_no_extra_is_separate():
    first = window(0, 1, 1, 1)
    for a, pair in zip(ARMS, [(5, 10), (8, 10), (6, 7)], strict=True):
        for p, v in zip(("mixed", "original"), pair, strict=True):
            first[a][p]["post"] = {"head": v}
    no_extra = deepcopy(first)
    no_extra.update(start=1, end=1, extra_slots=0)
    no_ref = deepcopy(first)
    no_ref.update(start=2, end=2)
    no_ref[F]["original"]["post"]["head"] = 0
    bad = deepcopy(first)
    bad.update(start=3, end=3)
    bad[G]["mixed"]["status"] = "overflow"
    result = road([first, no_extra, no_ref, bad], "head", "post")
    assert result["absolute_common"] == 3 and result["ratio_common"] == 1
    assert result[F]["below_half"] == [] and result[S]["median"] == pytest.approx(6/7)
    assert result[G]["absolute_sum"] == 24 and result[S]["absolute_sum"] == 18
    assert result["pairs"][GS]["ratio_up_absolute_down"] == [0]
    assert result["pairs"][GS]["weaker"] == [0, 1, 2]


def test_projection_uses_three_common_probes_and_a_strict_boundary():
    windows = [window(i, 1, 1, 1) for i in range(3)]
    data = [(-1., -1.25, 0.), (-1.1, 0., -2.), (None, -3., 1.)]
    for w, values in zip(windows, data, strict=True):
        for a, proj in zip(ARMS, values, strict=True):
            obs = dict(status="absent") if proj is None else dict(
                status="ok", cosine=proj/4, projection=proj
            )
            w[a]["mixed"]["source_conflicts"] = {"probe": obs}
    out = conflicts(windows, "probe")
    assert out["common"] == 2 and out[F]["strong"] == [1]
    assert out["pairs"][GS] == dict(new=[1], gone=[0])
    assert out["pairs"][FS] == dict(new=[], gone=[])
    with pytest.raises(ValueError, match="Duplicate"):
        conflicts([windows[0], windows[0]], "probe")
