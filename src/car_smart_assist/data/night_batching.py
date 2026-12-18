"""Pair v2 training slots without changing which base images share a batch."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

import numpy as np
from torch.utils.data import RandomSampler


@dataclass(frozen=True)
class BatchProfiles:
    batch_size: int
    replay: tuple[tuple[int, ...], ...]
    external: tuple[tuple[int, ...], ...]


def _counts(targets):
    """Total, eight traffic class counts, then three area counts per class at long side 960."""
    cells = [0] * 24
    for category, area in targets:
        if category not in range(8) or not 0 < area <= 960 * 540:
            raise ValueError("Unexpected night traffic target")
        cells[3 * category + int(area >= 64) + int(area >= 256)] += 1
    return (sum(cells), *(sum(cells[k:k+3]) for k in range(0, 24, 3)), *cells)


def batch_profiles(replay, external, batch_size):
    """Use the signed plan order and original annotation precision, never model scores."""
    def external_targets(row):
        for item in row["targets"]:
            left, top, right, bottom = item["box"]
            yield item["class_id"], (right - left) * (bottom - top) * 9 / 16

    a = tuple(_counts((c, w * 960 * h * 540) for c, _, _, w, h in row["boxes"])
              for row in replay)
    b = tuple(_counts(external_targets(row)) for row in external)
    if not a or len(a) != len(b) or not np.array_equal(np.sum(a, axis=0)[:9], np.sum(b, axis=0)[:9]):
        raise ValueError("Night pairing requires equal image and per-class quotas")
    return BatchProfiles(batch_size, a, b)


def matched_order(order, base_counts, profiles):
    """Minimize the batch discrepancy, keeping the random order as a no-regression candidate."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    size = profiles.batch_size
    base = len(base_counts)
    count = len(profiles.replay)
    n = base + count
    seq = np.asarray(order, dtype=np.int64)
    if (size < 1 or count < 1 or len(profiles.external) != count
            or seq.shape != (n,) or not np.array_equal(np.sort(seq), np.arange(n))):
        raise ValueError("Night pairing requires a full permutation")
    positions = np.flatnonzero(seq >= base)
    owner = positions // size
    # Compress to the batches with extra images; a partial final batch is never dropped.
    active, group = np.unique(owner, return_inverse=True)
    group = group.reshape(-1)
    anchor = np.asarray(profiles.replay, dtype=np.float64)[seq[positions] - base]
    donors = np.asarray(profiles.external, dtype=np.float64)

    def aggregate(values):
        summed = np.zeros((len(active), values.shape[1]), dtype=np.float64)
        np.add.at(summed, group, values)
        return summed

    target = aggregate(anchor)
    original_count = np.bincount(np.flatnonzero(seq < base) // size,
                                 weights=np.asarray(base_counts)[seq[seq < base]],
                                 minlength=(n + size - 1) // size)
    # The common base cancels in the numerator. Protect sparsely labelled batches
    # by normalizing each discrepancy by one plus the reference batch's total.
    weight = (1.0 + original_count[active] + target[:, 0]) ** -2

    def cost(assignment):
        delta = aggregate(donors[assignment]) - target
        return float((weight * np.einsum("ij,ij->i", delta, delta)).sum())

    initial = seq[positions] - base
    # Exact assignment for individual slots. Multiple slots in one batch can compensate.
    slot_cost = cdist(anchor, donors, metric="sqeuclidean") * weight[group, None]
    _, seed = linear_sum_assignment(slot_cost)
    initial_cost = cost(initial)
    mapping = seed if cost(seed) < initial_cost else initial.copy()
    same_batch = group[:, None] == group[None, :]
    for _ in range(count):
        current = donors[mapping]
        residual = (aggregate(current) - target)[group]
        # Replacing i with j leaves residual[i] - current[i] + current[j].
        replacement = cdist(current - residual, current, metric="sqeuclidean")
        delta = (replacement - replacement.diagonal()[:, None]) * weight[group, None]
        gain = delta + delta.T
        gain[same_batch] = np.inf
        i, j = np.unravel_index(gain.argmin(), gain.shape)
        if gain[i, j] >= -1.e-12:
            break
        mapping[i], mapping[j] = mapping[j], mapping[i]
    if cost(mapping) > initial_cost or not np.array_equal(np.sort(mapping), np.arange(count)):
        raise RuntimeError("Night pairing increased the objective or changed exposure")
    result = seq.copy()
    result[positions] = base + mapping
    return result.tolist()


class PairedNightSampler(RandomSampler):
    """Keep the installed RandomSampler's draws, including its end-of-epoch RNG consumption."""

    def __init__(self, dataset, profiles, generator):
        super().__init__(dataset, generator=generator)
        self.profiles = profiles
        n = dataset.night_mix.base_size
        if len(dataset) != n + len(profiles.external):
            raise ValueError("Training positions and night plan differ")
        self.base_counts = tuple(len(r["cls"]) for r in dataset.labels[:n])

    def __iter__(self):
        source = super().__iter__()
        order = list(islice(source, len(self)))
        yield from matched_order(order, self.base_counts, self.profiles)
        if next(source, None) is not None:
            raise RuntimeError("Unexpected extra sampler draw")
