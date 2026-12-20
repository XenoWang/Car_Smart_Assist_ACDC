"""Paired analysis for the four frozen night detection conditions."""

import math
from collections import Counter

import numpy as np
import torch

from _obstacle_windows import alignment

ARMS = ("full", "p0", "p1", "joint")


def effects(values):
    """Factorial contrasts for one set of common observations, in original units."""
    if set(values) != set(ARMS) or not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Need four finite observations")
    base, zoom, precision, joint = (values[k] for k in ARMS)
    return dict(
        values=values,
        p0=zoom - base,
        p1=precision - base,
        p0_after_p1=joint - precision,
        p1_after_p0=joint - zoom,
        joint_gain=joint - base,
        interaction=(joint - zoom) - (precision - base),
    )


def paired_support(rows, field):
    """Preserve identity even when new and lost boxes cancel in a count."""
    seen = set()
    patterns = Counter()
    success = {name: set() for name in ARMS}
    for row in rows:
        key = row["image"], row["raw_id"]
        if key in seen:
            raise ValueError("Duplicate raw object")
        seen.add(key)
        flags = []
        for arm in ARMS:
            value = row[arm][field]
            if not math.isfinite(value) or value < 0:
                raise ValueError("Missing or invalid support")
            if value:
                success[arm].add(key)
            flags.append("1" if value else "0")
        patterns["".join(flags)] += 1

    base, zoom, precision, joint = (success[arm] for arm in ARMS)
    a, b = zoom - base, precision - base
    gained = a | b
    return dict(
        n=len(seen),
        counts=effects({name: len(s) for name, s in success.items()}),
        patterns=dict(patterns),
        gain_union=len(gained),
        gain_overlap=len(a & b),
        p0_gains_kept=len(a & joint),
        p1_gains_kept=len(b & joint),
        union_kept=len(gained & joint),
        union_lost=len(gained - joint),
        joint_only=len(joint - base - gained),
        retained_baseline=len(base & joint),
        lost_baseline={arm: len(base - s) for arm, s in success.items()},
        joint_lost_vs_p0=len(zoom - joint),
        joint_lost_vs_p1=len(precision - joint),
    )


def contests(shortlist, overlaps, foreground, owners, raw_ids):
    """For one image, return only true multi-GT proposals, indexed by raw GT identity."""
    if (
        shortlist.ndim != 2
        or shortlist.dtype != np.bool_
        or shortlist.shape != overlaps.shape
        or foreground.shape != owners.shape
        or owners.shape != (shortlist.shape[1],)
        or len(raw_ids) != shortlist.shape[0]
        or len(set(raw_ids)) != len(raw_ids)
    ):
        raise ValueError("Invalid competition layout")
    counts = shortlist.sum(axis=0)
    if not np.array_equal(counts > 0, foreground):
        raise ValueError("Assignment disagrees with candidate union")
    chosen = np.flatnonzero(foreground)
    if np.any(owners[chosen] < 0) or np.any(owners[chosen] >= len(raw_ids)):
        raise ValueError("Assignment owner out of range")
    single = np.flatnonzero(counts == 1)
    if not shortlist[owners[single], single].all():
        raise ValueError("Sole candidate lost its anchor")
    result = []
    for idx in np.flatnonzero(counts > 1):
        candidates = np.flatnonzero(shortlist[:, idx])
        winner = int(owners[idx])
        quality = overlaps[:, idx]
        # The pinned TAL resolver takes argmax across all GTs, not just entrants.
        if not np.isfinite(quality).all() or winner != int(np.argmax(quality)):
            raise ValueError("Invalid overlap winner")
        result.append(
            dict(
                anchor=int(idx),
                entrants=[raw_ids[i] for i in candidates],
                quality=[float(quality[i]) for i in candidates],
                winner=raw_ids[winner],
                winning_quality=float(quality[winner]),
                winner_shortlisted=bool(shortlist[winner, idx]),
                lost=[raw_ids[i] for i in candidates if i != winner],
            )
        )
    return result


def source_conflict(road, other):
    """Project a second source's summed gradient onto the road-source gradient."""
    if road is None or other is None:
        return {"status": "absent"}
    result = alignment(road, other)
    if result["status"] == "ok":
        result["negative"] = result["cosine"] < 0
        result["strong"] = result["projection"] < -1
    return result


def gradient_effects(vectors):
    """Interaction of matched, window-summed parameter gradients at one layer."""
    if set(vectors) != set(ARMS):
        raise ValueError("Missing arm")
    if any(v is None for v in vectors.values()):
        return {"status": "unavailable"}
    if len({v.shape for v in vectors.values()}) != 1:
        raise ValueError("Probe shapes differ")
    base, zoom, probability, joint = (vectors[a].flatten().double() for a in ARMS)
    if not torch.isfinite(torch.cat((base, zoom, probability, joint))).all():
        return {"status": "nonfinite"}
    a, b = zoom - base, probability - base
    joint_delta = joint - base
    residual = float((joint_delta - a - b).norm())
    size_a, size_b = float(a.norm()), float(b.norm())
    denominator = size_a + size_b
    direction = alignment(a, b)
    return dict(
        status=direction["status"],
        p0_norm=size_a,
        p1_norm=size_b,
        joint_norm=float(joint_delta.norm()),
        baseline_norm=float(base.norm()),
        cosine=direction.get("cosine"),
        residual=residual,
        relative_residual=residual / denominator if denominator else None,
    )
