"""Matched timing and order sensitivity for the two safe-zoom candidates."""

from collections import Counter, defaultdict
from math import fsum, isclose, isfinite
from statistics import median

ROT, FIRST = ARMS = ("rotating", "frontload")
HISTORY = (42, 43, 44, 42)
NEW = ((43, 44, 42, 42), (44, 42, 43, 42))
ORDERS = (HISTORY, *NEW)


def order_id(order):
    return "-".join(map(str, order))


def check_order(order, batches, width=515):
    """Match positions, not seed alone: one new order contains adjacent 42s."""
    if tuple(order) not in ORDERS or len(batches) != 4 * width:
        raise ValueError("Unexpected sequence or batch count")
    for i, t in enumerate(batches):
        segment = i // width
        if (t["index"], t["segment"], t["seed"]) != (i, segment, order[segment]):
            raise ValueError("Misplaced or repeated batch")


def check_dose(batches, plan, reference):
    """Match each scheduled slot to an independently sealed safe crop and pixel digest."""
    if not plan or plan.keys() != reference.keys():
        raise ValueError("Different eligible image population")
    seen = set()
    actual = {a: defaultdict(list) for a in ARMS}
    for t in batches:
        phase, segment = t["phase"], t["segment"]
        released = phase in ("steady", "tail")
        eligible = {i for i, image in enumerate(t["items"]) if image in plan}
        if eligible != set(t["eligible"]) or set(t["safe_crops"]) != {str(i) for i in eligible}:
            raise ValueError("Changed eligibility mask")
        for a in ARMS:
            slots = t[a]["applied_slots"]
            if len(slots) != len(set(slots)) or not set(slots) <= eligible:
                raise ValueError("Invalid zoom slots")
            if set(t[a]["digests"]) != {str(j) for j in slots}:
                raise ValueError("Missing or extra pixel digest")
        for j in eligible:
            image = t["items"][j]
            if (image, segment) in seen:
                raise ValueError("Repeated image within a pass")
            seen.add((image, segment))
            crop, signature = reference[image]
            if t["safe_crops"][str(j)] != crop:
                raise ValueError("Crop drift")
            for a in ARMS:
                expected = released or segment == (plan[image] if a == ROT else 0)
                value = t[a]["digests"].get(str(j))
                if value != (signature if expected else None):
                    raise ValueError("Wrong zoom pass or pixels")
                if expected:
                    actual[a][image].append((segment, t["index"]))
    if len(seen) != 4 * len(plan):
        raise ValueError("Missing eligible exposure")
    for image, turn in plan.items():
        for a, first in ((ROT, turn), (FIRST, 0)):
            if [i for i, _ in actual[a][image]] != [first, 3]:
                raise ValueError("Budget differs between images")
        if actual[ROT][image][-1] != actual[FIRST][image][-1]:
            raise ValueError("Different fixed-phase exposure")
    return {a: dict(actual[a]) for a in ARMS}


def compare(values):
    """All differences are first-pass minus rotating. No ratio for a zero control."""
    base, new = (values[a] for a in ARMS)
    if any(x is not None and not isfinite(x) for x in (base, new)):
        raise ValueError("Nonfinite comparison")
    diff = None if base is None or new is None else new - base
    return {**values, "difference": diff, "relative": diff / base if base and diff is not None else None}


def stability(reports):
    """Summarize order-wise contrasts without pooling windows or repeating the anchor."""
    if set(reports) != {order_id(q) for q in ORDERS}:
        raise ValueError("Need the sealed order and exactly two cyclic permutations")
    keys = set(next(iter(reports.values())))
    if not keys or any(set(v) != keys for v in reports.values()):
        raise ValueError("Different metric coverage")

    def describe(values):
        valid = [v for v in values if v is not None]
        return dict(
            valid=len(valid),
            missing=len(values) - len(valid),
            higher=sum(v > 0 for v in valid),
            lower=sum(v < 0 for v in valid),
            tied=sum(v == 0 for v in valid),
            minimum=min(valid, default=None),
            median=median(valid) if valid else None,
            maximum=max(valid, default=None),
        )

    result = {}
    for key in sorted(keys):
        pairs = {name: compare(v[key]) for name, v in reports.items()}
        result[key] = dict(
            orders=pairs,
            difference=describe([p["difference"] for p in pairs.values()]),
            relative=describe([p["relative"] for p in pairs.values()]),
        )
    return result


def supervision(rows, original, field):
    """Track original whole-view identities, slot turnover and first support per order."""
    if field not in ("positive", "up"):
        raise ValueError("Bad supervision field")
    flags = defaultdict(lambda: {a: [] for a in ARMS})
    seen = set()
    counts = {a: set() for a in ARMS}
    for r in rows:
        key = r["image"], r["raw_id"]
        token = (*key, r["segment"])
        if token in seen or key not in original:
            raise ValueError("Missing reference or repeated exposure")
        seen.add(token)
        history = flags[key]
        for a in ARMS:
            value = r[a][field]
            if value < 0 or not isfinite(value):
                raise ValueError("Invalid supervision")
            if value:
                history[a].append(r["batch"])
                counts[a].add(token)
    existing = {key for key in flags if original[key][field]}
    reference = {k for k in seen if k[:2] in existing}
    result = dict(
        exposures=len(seen), unique=len(flags), existing=len(existing),
        gained=len(counts[FIRST] - counts[ROT]), lost=len(counts[ROT] - counts[FIRST]),
    )
    for a in ARMS:
        result[a] = dict(
            supported=len(counts[a]),
            ever=sum(bool(v[a]) for v in flags.values()),
            frequency=dict(Counter(len(v[a]) for v in flags.values())),
            existing_lost=len(reference - counts[a]),
            existing_never=sum(not flags[k][a] for k in existing),
            new=len(counts[a] - reference),
        )
    shifts = [min(v[FIRST]) - min(v[ROT]) for v in flags.values() if v[FIRST] and v[ROT]]
    result.update(
        earlier=sum(x < 0 for x in shifts), later=sum(x > 0 for x in shifts),
        unchanged=sum(x == 0 for x in shifts),
    )
    return result


def pair_views(rows):
    """Swap only the two displaced observations. Preserve the other two at their own times."""
    groups = defaultdict(dict)
    for r in rows:
        group = groups[r["image"], r["raw_id"]]
        if r["segment"] in group:
            raise ValueError("Duplicate exposure")
        group[r["segment"]] = r
    for group in groups.values():
        if group.keys() != {0, 1, 2, 3}:
            raise ValueError("Incomplete history")
        turn = group[0]["assigned_pass"]
        if turn not in (0, 1, 2, None):
            raise ValueError("Invalid rotation pass")
        for i, x in group.items():
            j = (turn if i == 0 else 0 if i == turn else i) if turn in (1, 2) else i
            y = group[j]
            if x["frontloaded"] != y["rotated"] or x["category"] != y["category"]:
                raise ValueError("Unmatched view")
            yield x, y


def decomposition(rows):
    """Decompose the same total change two ways, excluding incomplete object histories."""
    parts = defaultdict(list)
    for r in rows:
        parts[r["image"], r["raw_id"]].append(r)
    complete = [
        r for items in parts.values()
        if all(x[a]["post_raise_l1"] is not None for x in items for a in ARMS)
        for r in items
    ]

    def split(pairs):
        terms = []
        for x, y in pairs:
            g, c = x[FIRST]["raise_l1"], x[FIRST]["clip"]
            h, d = y[ROT]["raise_l1"], y[ROT]["clip"]
            terms.append(((g - h) * (c + d) / 2, (c - d) * (g + h) / 2))
        return dict(signal=fsum(t[0] for t in terms), coefficient=fsum(t[1] for t in terms))

    result = dict(common=len(complete), excluded=len(rows) - len(complete))
    if not complete:
        return dict(**result, delta=None, same_slot=None, same_view=None)
    delta = fsum(x[FIRST]["post_raise_l1"] - x[ROT]["post_raise_l1"] for x in complete)
    slot, view = split((r, r) for r in complete), split(pair_views(complete))
    for values in (slot, view):
        if not isclose(fsum(values.values()), delta, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("Clipped total does not reconcile")
    return dict(**result, delta=delta, same_slot=slot, same_view=view)


def conflicts(windows, probe):
    """Never equate matching batch numbers in two different orders."""
    if len({w["start"] for w in windows}) != len(windows):
        raise ValueError("Duplicate window")
    statuses = {a: Counter() for a in ARMS}
    valid = []
    for w in windows:
        points = {a: w[a]["mixed"]["source_conflicts"][probe] for a in ARMS}
        for a, p in points.items():
            statuses[a][p["status"]] += 1
        if all(p["status"] == "ok" for p in points.values()):
            if not all(isfinite(p[k]) for p in points.values() for k in ("cosine", "projection")):
                raise ValueError("Invalid projection")
            valid.append((w["start"], points))
    strong = {a: {i for i, p in valid if p[a]["projection"] < -1} for a in ARMS}
    result = dict(
        total=len(windows), common=len(valid),
        new=sorted(strong[FIRST] - strong[ROT]), gone=sorted(strong[ROT] - strong[FIRST]),
    )
    for a in ARMS:
        result[a] = dict(
            statuses=dict(statuses[a]), strong=len(strong[a]),
            rate=len(strong[a]) / len(valid) if valid else None,
            negative=sum(p[a]["cosine"] < 0 for _, p in valid),
            cosine_median=median(p[a]["cosine"] for _, p in valid) if valid else None,
        )
    return result


def road(windows, metric, stage):
    """Use each arm's own same-view no-extra path, then intersect valid windows."""
    valid = []
    for w in windows:
        if not w["road"] or not w["extra_slots"]:
            continue
        paths = [w[a][k] for a in ARMS for k in ("mixed", "original")]
        if not all(p["status"] == "ok" and stage in p for p in paths):
            continue
        if not all(p[stage][metric] > 0 for p in paths[1::2]):
            continue
        valid.append(w)
    result = dict(total=len(windows), common=len(valid))
    weak = {}
    for a in ARMS:
        ratios = {
            w["start"]: w[a]["mixed"][stage][metric] / w[a]["original"][stage][metric]
            for w in valid
        }
        weak[a] = {i for i, value in ratios.items() if value < 0.5}
        result[a] = dict(
            median=median(ratios.values()) if ratios else None,
            below_half=len(weak[a]),
            rate=len(weak[a]) / len(valid) if valid else None,
            above_double=sum(v > 2 for v in ratios.values()),
            weak_starts=sorted(weak[a]),
            mixed_sum=fsum(w[a]["mixed"][stage][metric] for w in valid) if valid else None,
        )
    result["new"] = sorted(weak[FIRST] - weak[ROT])
    result["gone"] = sorted(weak[ROT] - weak[FIRST])
    return result
