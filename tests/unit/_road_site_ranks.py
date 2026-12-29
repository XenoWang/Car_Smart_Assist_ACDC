"""Locked channel contrasts for scored detections. No score threshold fitting."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np


FIXED = {8: (45, 4, 42), 16: (5, 41, 18)}
GROUPS = ("fragment", "tiny", "road")


def _weights(seq):
    counts = Counter(seq)
    return np.array([1 / (len(counts) * counts[s]) for s in seq], dtype=float)


def compare(left, right):
    """Probability that a left observation ranks higher, with ties split equally."""
    if not left or not right:
        return None, None
    a, b = [np.asarray([v for _, v in group], dtype=float) for group in (left, right)]
    if a.ndim != 1 or b.ndim != 1 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite scalar channel evidence")
    wins = (a[:, None] > b).astype(float) + .5 * (a[:, None] == b)
    w, v = [_weights([s for s, _ in group]) for group in (left, right)]
    return float(wins.mean()), float(w @ wins @ v)


def scored(frame):
    """Keep actual E ownership. The same anchor in a different view is a new point."""
    seen = set()
    sources = frame["e"]["audit"]["origins"]
    catalog = {}
    for name, view in frame["views"].items():
        catalog[name] = {(p["anchor"], p["gt"]): p for p in view["points"]}
        if len(catalog[name]) != len(view["points"]):
            raise ValueError("Ambiguous point identity")
    result = []
    for row in frame["outputs"]:
        i = row["e_index"]
        if i in seen:
            raise ValueError("Repeated scored detection")
        seen.add(i)
        if row["kind"] not in GROUPS:
            continue
        origin, idx = sources[i]
        name = "full" if origin == "base" else "local"
        if origin not in ("base", "local") or row["view"] != name:
            raise ValueError("Changed view attribution")
        if frame["views"][name]["anchors"][idx] != row["anchor"]:
            raise ValueError("Changed anchor attribution")
        p = catalog[name][row["anchor"], row["gt"]]
        v = np.asarray(p["feature"]["contribution"], dtype=float)
        if v.shape != (64,) or not np.isfinite(v).all():
            raise ValueError("Bad feature projection")
        level = p["stride"]
        if level not in FIXED:
            if level != 32:
                raise ValueError("Unknown stride")
            continue
        total = float(np.abs(v).sum())
        if not total:
            raise ValueError("No channel mass for a scored obstacle")
        cols = {str(k): float(v[k]) for k in FIXED[level]}
        result.append(dict(image=frame["image"], site=frame["site"], seq=frame["seq"],
                           view=name, stride=level, kind=row["kind"], e_index=i, anchor=p["anchor"],
                           gt=row["gt"], score=p["score"], channels=cols, total=total))
    if seen != set(frame["e"]["eligible"]):
        raise ValueError("Incomplete scored detection inventory")
    return result


def contrasts(points, sites):
    """Stratify by view/level/site, report absences and never reverse an AUC."""
    site_set = sorted(set(sites))
    if not site_set or any(p["site"] not in site_set for p in points):
        raise ValueError("Unregistered site")
    bag = defaultdict(list)
    for p in points:
        if p["kind"] not in GROUPS or p["view"] not in ("full", "local"):
            raise ValueError("Unexpected group or view")
        bag[p["view"], p["stride"], p["site"], p["kind"]].append(p)
    rows = []
    for view in ("full", "local"):
        for stride, chosen in FIXED.items():
            for site in site_set:
                for first, second in combinations(GROUPS, 2):
                    lhs, rhs = (bag[view, stride, site, group] for group in (first, second))
                    for key in (*map(str, chosen), "sum", "share", "confidence"):
                        def extract(p):
                            if key == "confidence":
                                return p["score"]
                            value = sum(p["channels"][str(k)] for k in chosen)
                            if key == "share":
                                return value / p["total"]
                            return value if key == "sum" else p["channels"][key]

                        a, b = [[(p["seq"], extract(p)) for p in side] for side in (lhs, rhs)]
                        auc, weighted = compare(a, b)
                        rows.append(dict(site=site, view=view, stride=stride, left=first, right=second,
                                         statistic=key, n_left=len(a), n_right=len(b),
                                         seq_left=len(set(s for s, _ in a)), seq_right=len(set(s for s, _ in b)),
                                         auc=auc, equal_sequence_auc=weighted))
    return rows
