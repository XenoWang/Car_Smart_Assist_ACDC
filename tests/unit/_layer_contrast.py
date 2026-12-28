"""Recording-level directional contrasts for frozen, same-layer feature maps.

The reference distribution assumes exchangeable recording groups. It describes
separation in these samples, not a causal test of where a model lost accuracy.
"""

import numpy as np

SEED = 42
PERMUTATIONS = 999
SOURCES = ("acdc", "bdd")


def _assignments(n, size):
    """The observed split comes first. One set of draws is shared by all layers."""
    rng = np.random.default_rng(SEED)
    subsets = np.empty((PERMUTATIONS + 1, size), dtype=np.int64)
    subsets[0] = np.arange(size)
    for draw in subsets[1:]:
        draw[:] = np.sort(rng.choice(n, size=size, replace=False))
    return subsets


def _u(groups, subsets):
    """Off-diagonal within-group similarities minus twice the cross similarity."""
    na = subsets.shape[1]
    nb = len(groups) - na
    if min(na, nb) < 2:
        raise ValueError("Two recordings per source are required")
    # Subtract a common origin to avoid cancellation for near-identical vectors.
    x = groups - groups.mean(axis=0)
    diagonal = np.einsum("ij,ij->i", x, x)
    a = np.zeros((len(subsets), x.shape[1]), dtype=np.float64)
    for column in subsets.T:
        a += x[column]
    b = x.sum(axis=0) - a
    aa = diagonal[subsets].sum(axis=1)
    bb = diagonal.sum() - aa
    left = (np.einsum("ij,ij->i", a, a) - aa) / (na * (na - 1))
    right = (np.einsum("ij,ij->i", b, b) - bb) / (nb * (nb - 1))
    cross = np.einsum("ij,ij->i", a, b) / (na * nb)
    return left + right - 2 * cross  # Negative estimates are possible.


def _calibrate(values):
    """One-sided max-Z correction across all nonconstant layers of one class."""
    draws = values[1:]
    mu, sd = draws.mean(axis=0), draws.std(axis=0)
    valid = sd > 64 * np.finfo(np.float64).eps
    z = np.zeros_like(values, dtype=np.float64)
    z[:, valid] = (values[:, valid] - mu[valid]) / sd[valid]
    limit = None
    if valid.any():
        maxima = z[1:, valid].max(axis=1)
        limit = float(np.quantile(maxima, 0.95, method="higher"))
    reports = []
    for i, observed in enumerate(values[0]):
        info = dict(u=float(observed), null_mean=float(mu[i]), null_sd=float(sd[i]),
                    degenerate=not bool(valid[i]), z=None, p=None, p_adj=None, exceeds=False)
        if valid[i]:
            threshold = float(z[0, i])
            # Include the observed allocation once; exact ties count against separation.
            info.update(
                z=threshold,
                p=(1 + int((z[1:, i] >= threshold).sum())) / len(values),
                p_adj=(1 + int((maxima >= threshold).sum())) / len(values),
                exceeds=threshold > limit,
            )
        reports.append(info)
    return limit, reports


def _class_report(selected, records, maps):
    index = {}
    images = {}
    for i in selected:
        row = records[i]
        src = row["source"]
        name = row["group"] if src == "acdc" else row["prefix"]
        key = (src, name)
        images.setdefault(row["image"], []).append(i)
        index.setdefault(key, set()).add(row["image"])
    keys = sorted(index)  # acdc precedes bdd
    report = dict(first=None, max_z95=None, layers={})
    for src in SOURCES:
        members = [index[k] for k in keys if k[0] == src]
        report[src + "_groups"] = len(members)
        report[src + "_images"] = sum(map(len, members))
        report[src + "_targets"] = sum(len(images[f]) for group in members for f in group)

    n = report["acdc_groups"]
    supported = min(n, len(keys) - n) >= 2
    report["supported"] = supported
    if supported:
        subsets = _assignments(len(keys), n)
    # A target contributes reciprocally to its image size and its group's image
    # count. A zero vector contributes zero and stays in both denominators.
    indices = [i for key in keys for f in sorted(index[key]) for i in images[f]]
    size = [sum(len(images[f]) for f in index[key]) for key in keys]
    starts = np.cumsum([0, *size[:-1]])
    weights = np.array([1 / (len(index[key]) * len(images[f]))
                        for key in keys for f in sorted(index[key]) for _ in images[f]])
    stats = []
    for name, matrix in maps.items():
        x = np.asarray(matrix, dtype=np.float64)[indices]
        norm = np.linalg.norm(x, axis=1)
        split = report["acdc_targets"]
        info = dict(zero_acdc=int((norm[:split] == 0).sum()),
                    zero_bdd=int((norm[split:] == 0).sum()))
        report["layers"][name] = info
        if supported:
            scaling = np.divide(weights, norm, out=np.zeros_like(norm), where=norm > 0)
            groups = np.add.reduceat(x * scaling[:, None], starts, axis=0)
            stats.append(_u(groups, subsets))
        else:
            info.update(u=None, null_mean=None, null_sd=None, degenerate=True,
                        z=None, p=None, p_adj=None, exceeds=False)
    if supported:
        report["max_z95"], calibrated = _calibrate(np.column_stack(stats))
        for name, layer in zip(maps, calibrated, strict=True):
            report["layers"][name].update(layer)
            if layer["exceeds"] and report["first"] is None:
                report["first"] = name
    return report


def contrast(records, maps):
    """Rows follow the original target order. Maps follow the observed graph order."""
    if not records or not maps:
        raise ValueError("Empty cohort or feature collection")
    ids, origins = set(), {}
    for r in records:
        sample = (r["image"], r["raw_id"])
        if sample in ids:
            raise ValueError("Repeated target")
        ids.add(sample)
        key = (r["source"], r["group"], r["prefix"])
        if (key[0] not in SOURCES or not all(key) or r["class_id"] not in (3, 6)
                or origins.setdefault(r["image"], key) != key):
            raise ValueError("Invalid or conflicting recording identity")
    for name, matrix in maps.items():
        if (not isinstance(name, str) or not name or matrix.ndim != 2
                or matrix.shape[0] != len(records) or not matrix.shape[1]
                or matrix.dtype.kind != "f" or not np.isfinite(matrix).all()):
            raise ValueError("Misaligned or nonfinite feature layer")
    classes = {}
    for c in (3, 6):
        selected = [i for i, row in enumerate(records) if row["class_id"] == c]
        classes[str(c)] = _class_report(selected, records, maps)
    return dict(seed=SEED, permutations=PERMUTATIONS, layer_order=list(maps), classes=classes)
