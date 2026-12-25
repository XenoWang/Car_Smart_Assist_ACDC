"""Independent examples for matching, competition, carry, clipping and obstacle diagnostics."""

from copy import deepcopy

import pytest
import torch
from _night_guard_gradient import (
    ARMS,
    FALLBACK as F,
    GUARD as G,
    ORDER,
    attach_windows,
    background,
    conflicts,
    paired_history,
    point_owner,
    populations,
    road,
    single_outcome,
    supervision,
    validate_dose,
)
from _night_guard_views import make_pair


def test_veto_restores_all_labels_without_transferring_a_filtered_index_to_the_other_slot():
    # One filtered label before two loaded boxes. At 2x the only original
    # center (100,572) is lost. The train forces a low scale. Slot 1 is road.
    boxes = [(110, 520, 111.5, 537), (99.5, 571, 101.75, 573.75), (560, 550, 570, 560)]
    items = [
        dict(raw_id=i, category=c, loaded_id=k, canvas=box,
             raw_area=(box[2]-box[0])*(box[3]-box[1])/1.44)
        for i, (box, c, k) in enumerate(zip(boxes, (2, 0, 7), (None, 0, 1), strict=True))
    ]
    img = torch.zeros((2, 3, 1152, 1152), dtype=torch.uint8)
    img[0, :, 570:574, 100] = 255
    img[1] = 99
    batch = dict(
        img=img, cls=torch.tensor([[0.], [7.], [8.]]), batch_idx=torch.tensor([0., 0., 1.]),
        bboxes=torch.tensor([[100.625, 572.375, 2.25, 2.75], [565, 555, 10, 10],
                             [400, 500, 18, 22]]) / 1152,
    )
    originals = {k: v.clone() for k, v in batch.items()}
    source = {0: dict(raw=items)}
    pair = make_pair(batch, source, True)
    left, changed, meta = pair[F]
    right, fixed, info = pair[G]
    assert meta["0"]["scale"] == 2 and info["0"]["scale"] == 1
    assert info["0"]["lost"] == [1]
    assert left["batch_idx"].tolist() == [0, 0, 0, 1]
    assert left["cls"].flatten().tolist() == [2, 0, 7, 8]
    assert [m["loaded_id"] for m in changed[0]["raw"]] == [0, 1, 2]
    assert [m["loaded_id"] for m in fixed[0]["raw"]] == [None, 0, 1]
    assert changed[0]["raw"][1]["view_box"] == (0, 566, 4.5, 571.5)
    assert torch.equal(left["bboxes"][-1], originals["bboxes"][-1])
    assert torch.equal(left["img"][1], originals["img"][1])
    assert not torch.equal(left["img"][0], originals["img"][0])
    assert all(torch.equal(v, right[k]) for k, v in originals.items())
    left["batch_idx"].add_(4)
    left["img"].zero_()
    assert all(torch.equal(v, right[k]) and torch.equal(v, batch[k]) for k, v in originals.items())
    for data, _, views in make_pair(batch, source, False).values():
        assert all(torch.equal(v, data[k]) for k, v in originals.items())
        assert views["0"]["scale"] == 1


def test_single_center_boundary_and_other_class_neighbors_have_independent_membership():
    def entry(i, cls, before, after, box):
        return dict(image="a", raw_id=i, category=cls, raw_area=25, veto=True,
                    safe3=dict(effective=[int(i == 2), 0, 0]), to1_25=dict(effective=[before, 0, 0]),
                    guarded=dict(effective=[after, 0, 0], decoded=box))

    # First center strictly after x=4 is x=12. Box 2 touches x=12 but excludes it.
    rows = [entry(0, 0, 0, 1, [4, 2, 13, 6]), entry(1, 4, 6, 2, [2, 2, 14, 6]),
            entry(2, 5, 1, 1, [12, 2, 21, 6])]
    groups, points = populations(rows)
    assert groups["neighbors"] == {("a", 1)}
    assert groups["rescued"] == groups["shared"] == {("a", 0)}
    assert groups["single"] == {("a", 0), ("a", 2)}
    assert not groups.get("recovered")
    assert groups["single_all"] == groups["single"]
    assert points["a", 0] == dict(stride=8, xy=[12, 4], shared=[1])
    with pytest.raises(ValueError, match="Duplicate"):
        populations([*rows, rows[0]])


def test_shared_geometry_does_not_imply_competition_or_ownership():
    point = dict(anchor=10, winner=1, shortlisted=False)
    assert point_owner(point, [3, 8], [], 3)["entrants"] == [8]
    event = dict(anchor=10, winner=8, entrants=[3, 8])
    lost = dict(point, shortlisted=True)
    assert point_owner(lost, [3, 8], [event], 3)["winner"] == 8
    with pytest.raises(ValueError, match="Missing contest"):
        point_owner(lost, [3, 8], [], 3)
    with pytest.raises(ValueError, match="Wrong contest"):
        point_owner(lost, [3, 8], [dict(event, winner=3)], 3)
    with pytest.raises(ValueError, match="loaded winner"):
        point_owner(point, [3], [], 3)


@pytest.mark.parametrize(
    "entrants,shortlisted,assigned,positive,rounded,up,result",
    [
        ([], False, 0, 0, 0, 0, "no_candidate"),
        ([7], False, 0, 0, 0, 0, "not_shortlisted"),
        ([1, 7], True, 0, 0, 0, 0, "lost_contest"),
        ([1, 7], True, 1, 0, 0, 0, "zero_score"),
        ([1], True, 1, 1, 1, 0, "rounded_to_zero"),
        ([1], True, 1, 1, 0, 0, "positive_without_up"),
        ([1], True, 1, 1, 0, 1, "up"),
    ],
)
def test_one_center_stages(entrants, shortlisted, assigned, positive, rounded, up, result):
    point = dict(entrants=entrants, shortlisted=shortlisted)
    item = dict(centers=1, points=[point], assigned=assigned, positive=positive, rounded=rounded, up=up)
    assert single_outcome(item) == result


def test_matching_checks_pass_and_pixel_identity_even_when_counts_agree():
    full = dict(scale=1, offset=[0, 0], pixel_sha256="original")
    crop = dict(scale=1.5, offset=[5, 2], pixel_sha256="crop")
    expected = {"a": dict(whole=full, to1_25=crop, guarded=full, input_sha256="in")}
    traces = []
    for i, seed in enumerate(ORDER):
        on = i in (0, 3)
        traces.append(dict(segment=i, seed=seed, phase="steady" if i == 3 else "warmup",
                           items=["a"], fingerprints=["in"],
                           to1_25=dict(enabled=on, views={"0": crop if on else full}),
                           guarded=dict(enabled=on, views={"0": full})))
    assert validate_dose(traces, expected) == {F: [1, 0, 0, 1], G: [0, 0, 0, 0]}
    with pytest.raises(ValueError, match="Repeated"):
        validate_dose([*traces[:3], traces[0]], expected)
    with pytest.raises(ValueError, match="Missing"):
        validate_dose(traces[:3], expected)
    traces[0][F]["views"]["0"] = dict(crop, pixel_sha256="swapped")
    with pytest.raises(ValueError, match="Wrong view"):
        validate_dose(traces, expected)


def exposure(i, left, right):
    def outcome(v):
        return dict(stage="positive" if v else "unassigned", raise_l1=v, lower_l1=0,
                    loc_sq=v*v, mass=v, up=int(v > 0), assigned=int(v > 0), positive=int(v > 0))
    return dict(image="a", raw_id=1, source="local", category=0, raw_area=8,
                segment=i, batch=i, phase="warmup", to1_25=outcome(left), guarded=outcome(right))


def baseline():
    ref = dict(positive=[1]*4, up=[1]*4)
    return {("a", 1): dict(batches=[0, 1, 2, 3], category=0, source="local", raw_area=8,
                           full=ref, frontload=ref)}


def window(i, x, y):
    def path(v):
        return dict(mixed=dict(status="overflow") if v is None else dict(status="ok", factor=v))
    return dict(start=i, end=i, phase="warmup", to1_25=path(x), guarded=path(y))


def test_equal_totals_can_hide_lost_exposures_and_unequal_clipped_strength():
    rows = [exposure(0, 4, 0), exposure(1, 0, 4), exposure(2, 1, 1), exposure(3, 1, 1)]
    attach_windows(rows, [window(0, .5, .5), window(1, 1, 1), window(2, 1, .25), window(3, 1, .75)])
    [h] = paired_history(rows[::-1], baseline())
    assert (h[F]["cumulative"], h[G]["cumulative"]) == (4, 5)
    stats = supervision(rows)
    assert stats[F]["pre"] == stats[G]["pre"] == 6
    assert stats["delta"] == dict(post=1, pre_effect=2, clip_effect=-1)
    change = stats["transfers"]["positive"]
    assert change["lost"] == change["gained"] == 1
    assert change["lost_unique"] == change["gained_unique"] == 0
    assert change["affected"] == 1 and change["retained"] == 2
    assert stats[G]["existing"]["full"]["up"]["lost"] == 1
    with pytest.raises(ValueError, match="repeated"):
        paired_history([*rows[:3], rows[0]], baseline())
    with pytest.raises(ValueError, match="membership"):
        paired_history([dict(rows[0], category=5), *rows[1:]], baseline())


def test_invalid_window_does_not_create_a_zero_or_an_apparent_loss():
    rows = [exposure(i, 1, 2) for i in range(4)]
    rows[-1]["phase"] = "tail"
    windows = [window(0, 1, .5), window(1, 1, None), window(2, .5, 1)]
    attach_windows(rows, windows)
    [item] = paired_history(rows, baseline())
    assert all(item[a]["cumulative"] is None for a in ARMS)
    stats = supervision(rows)
    assert stats["common"] == 2 and stats["by_gt"]["comparable"] == 0
    assert stats[F]["post"] == 1.5 and stats[G]["post"] == 3
    assert supervision(rows[-1:])["delta"] is None
    with pytest.raises(ValueError, match="Ambiguous"):
        attach_windows(rows, windows + windows[:1])
    with pytest.raises(ValueError, match="Missing complete"):
        attach_windows(rows, windows[1:])


def test_background_uses_identical_slots_and_each_arms_own_factor():
    def path(scale):
        v = dict(slot=0, source="local", values={"person": {"content": dict(count=4, zeros=1, l1=2)}})
        return dict(views={"0": dict(scale=scale)}, background_zones=[v])
    batch = {F: path(1.5), G: path(1)}
    values = background([window(0, 1, .5), window(1, None, 1)], [batch, batch])
    assert values["warmup.veto.local.person.content."+F]["post"] == 2
    out = values["warmup.all.local.person.content."+G]
    assert (out["post"], out["count"], out["post_per_million"]) == (1, 4, 250000)


def test_road_uses_own_reference_and_keeps_no_extra_windows_in_absolute_totals():
    def pair(mix, ref, projection):
        obs = dict(status="ok", projection=projection, cosine=-.8)
        return dict(mixed=dict(status="ok", post=dict(head=mix), source_conflicts={"p": obs}),
                    original=dict(status="ok", post=dict(head=ref)))

    first = dict(start=0, road=1, extra_slots=1, to1_25=pair(1, 2, -1), guarded=pair(2, 5, -1.1))
    second = dict(start=1, road=1, extra_slots=0, to1_25=pair(3, 2, 0), guarded=pair(0, 2, 0))
    third = deepcopy(first)
    third["start"] = 2
    third[G]["original"]["post"]["head"] = 0
    third[G]["mixed"]["source_conflicts"]["p"] = dict(status="absent")
    stats = road([first, second, third], "head", "post")
    assert (stats["absolute_common"], stats["ratio_common"]) == (3, 1)
    assert stats["new"] == [0] and stats["gone"] == []
    assert stats[F]["absolute_sum"] == 5 and stats[G]["absolute_sum"] == 4
    result = conflicts([first, second, third], "p")
    assert result["common"] == 2 and result["new"] == [0]
    assert result[G]["statuses"] == {"ok": 2, "absent": 1}
