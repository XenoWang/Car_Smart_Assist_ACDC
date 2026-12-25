"""Build two disjoint batches solely from the training loader, before any reference lookup."""

from hashlib import sha256

import torch
from _night_guard_gradient import ARMS, FALLBACK, GUARD

from car_smart_assist.data.night_center_guard import choose_guarded_view
from car_smart_assist.data.night_zoom_fallback import NightView, choose_fallback, normalized_boxes


def make_pair(batch, entries, enabled):
    """The shared eligibility mask is the fourth arm's population, including vetoed images."""
    choices = {}
    for j, entry in entries.items():
        take = batch["batch_idx"].flatten() == j
        labels = torch.cat((batch["cls"][take].reshape(-1, 1), batch["bboxes"][take]), dim=1)
        rows = entry["raw"]
        if [r["raw_id"] for r in rows] != list(range(len(rows))):
            raise ValueError("Wrong raw order")
        before, _ = choose_fallback(rows, minimum=1.25)
        after = choose_guarded_view(rows, labels.float().numpy())
        if after.candidate != before:
            raise ValueError("Different initial candidates")
        choices[j] = {FALLBACK: before, GUARD: after.view, "lost": list(after.lost_ids)}
    return {a: render_batch(batch, entries, choices, a, enabled) for a in ARMS}


def render_batch(batch, entries, choices, arm, enabled):
    images = batch["img"].clone()
    categories, coordinates, indices = [], [], []
    active, views = {}, {}
    for j in range(len(images)):
        take = batch["batch_idx"].flatten() == j
        cls = batch["cls"][take]
        boxes = batch["bboxes"][take]
        if j in entries:
            entry = entries[j]
            raw = entry["raw"]
            candidate = choices[j][FALLBACK]
            view = choices[j][arm] if enabled else NightView()
            if view.scale != 1:
                images[j] = view.render(batch["img"][j])
                projected = [view.project(m["canvas"]) for m in raw]
                boxes = torch.from_numpy(normalized_boxes(projected))
                cls = cls.new_tensor([m["category"] for m in raw]).reshape(-1, 1)
                raw = [dict(m, loaded_id=i, view_box=projected[i]) for i, m in enumerate(raw)]
            # MixedWindow uses a non-null pivot only as membership, never for cropping.
            pivot = candidate.source_box if candidate.scale > 1 else None
            active[j] = dict(entry, raw=raw, pivot=pivot)
            views[str(j)] = dict(
                scale=view.scale, offset=[view.left, view.top], candidate=candidate.scale,
                lost=choices[j]["lost"] if arm == GUARD else [],
                pixel_sha256=sha256(images[j].numpy().tobytes()).hexdigest(),
            )
        categories.append(cls)
        coordinates.append(boxes)
        indices.append(batch["batch_idx"].new_full((len(cls),), j))
    result = dict(batch, img=images, cls=torch.cat(categories), bboxes=torch.cat(coordinates),
                  batch_idx=torch.cat(indices))
    if len(result["batch_idx"]) != len(result["bboxes"]):
        raise ValueError("Unaligned label indices")
    for j in range(len(images)):
        if j in entries and views[str(j)]["scale"] > 1:
            continue
        assert torch.equal(images[j], batch["img"][j])
        for k in ("cls", "bboxes"):
            assert torch.equal(result[k][result["batch_idx"] == j],
                               batch[k][batch["batch_idx"].flatten() == j])
    return result, active, views
