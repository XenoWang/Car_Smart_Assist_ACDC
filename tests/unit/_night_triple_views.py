"""Build independently allocated views and verify the real policy differences by image slot."""

from itertools import combinations

import torch
from _night_guard_gradient import FALLBACK, GUARD, ORDER
from _night_guard_views import make_pair, render_batch

from car_smart_assist.data.night_center_guard import choose_guarded_fallback
from car_smart_assist.data.night_zoom_fallback import NightView
from car_smart_assist.data.night_zoom_frontload import frontload_enabled

STEPPED = "stepped"
ARMS = (FALLBACK, GUARD, STEPPED)
PAIRS = tuple(combinations(ARMS, 2))


def pair_name(left, right):
    return left + "__" + right


def make_three(batch, entries, enabled):
    """Keep the common fourth-arm eligibility mask, even on a veto or a held pass."""
    triple = make_pair(batch, entries, enabled)
    choices, decisions = {}, {}
    for j, entry in entries.items():
        take = batch["batch_idx"].flatten() == j
        labels = torch.cat((batch["cls"][take].reshape(-1, 1), batch["bboxes"][take]), dim=1)
        result = choose_guarded_fallback(entry["raw"], labels.float().numpy())
        first = next((s.candidate for s in result.attempts if s.candidate is not None), NightView())
        choices[j] = {FALLBACK: first, STEPPED: result.view}
        decisions[str(j)] = [
            dict(scale=s.scale, reason=s.reason, lost_ids=list(s.lost_ids),
                 offset=[s.candidate.left, s.candidate.top] if s.candidate else None)
            for s in result.attempts
        ]
    triple[STEPPED] = render_batch(batch, entries, choices, STEPPED, enabled)
    for j, trace in decisions.items():
        # Keep decision history distinct from the view that actually entered the batch.
        sixth = triple[STEPPED][2][j]
        sixth["attempts"] = trace
        sixth["lost"] = [i for s in trace for i in s["lost_ids"]]
    for k in ("img", "batch_idx", "bboxes", "cls"):
        ptrs = [triple[a][0][k].data_ptr() for a in ARMS if triple[a][0][k].numel()]
        if len(ptrs) != len(set(ptrs)) or batch[k].data_ptr() in ptrs:
            raise ValueError("Views share mutable input storage")
    return triple


def check_slots(triple, entries, expected, enabled):
    """Require a slot match for every arm, including the common full-image passes."""
    slots = {str(j) for j in entries}
    for arm in ARMS:
        if set(triple[arm][2]) != slots:
            raise ValueError("Missing or extra night slot")
    for j, entry in entries.items():
        name = entry["image"]
        sealed = expected[name]
        for arm in ARMS:
            slot = triple[arm][2][str(j)]
            ref = sealed[arm if enabled else "whole"]
            if slot["candidate"] != sealed[FALLBACK]["scale"] or any(
                slot[k] != ref[k] for k in ("scale", "offset", "pixel_sha256")
            ):
                raise ValueError("Wrong actual view or candidate")
        if triple[GUARD][2][str(j)]["lost"] != sealed[GUARD]["lost_ids"]:
            raise ValueError("Wrong original veto IDs")
        if triple[STEPPED][2][str(j)]["attempts"] != sealed[STEPPED]["attempts"]:
            raise ValueError("Changed retry path")


def differences(views):
    """Equal slot counts or two non-unit scales do not mean equal images."""
    if set(views) != set(ARMS) or any(
        set(views[a]) != set(views[FALLBACK]) for a in ARMS
    ):
        raise ValueError("Unpaired slots")
    result = {}
    for a, b in PAIRS:
        result[pair_name(a, b)] = sorted(
            int(j) for j, v in views[a].items()
            if any(v[k] != views[b][j][k] for k in ("scale", "offset", "pixel_sha256"))
        )
    return result


def gate(clocks, index, segment, seed, sealed, *, sequence=ORDER):
    """Use the live stream state and check against the separately archived pass boundary."""
    first, _, phase = sealed
    if len(clocks) != 6 or any(
        w.start != first or w.next_index != index for w in clocks
    ):
        raise ValueError("Mismatched accumulation state")
    if (len(sequence) != 4 or not 0 <= segment < 4
            or index // 515 != segment or sequence[segment] != seed):
        raise ValueError("Wrong pass identity")
    on = frontload_enabled(
        batch_index=index, batches_per_pass=515, window_start=first, last_warmup_batch=1545
    )
    if on != (segment == 0 or phase in ("steady", "tail")):
        raise ValueError("Wrong enablement boundary")
    return on
