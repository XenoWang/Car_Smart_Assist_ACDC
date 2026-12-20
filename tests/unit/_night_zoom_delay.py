"""Accounting for the frozen comparison of safe zoom activation times."""

import math
from collections import Counter, defaultdict

ARMS = ("full", "always", "delayed")


def paired_exposures(records, field):
    """One observation is a (pass, image, raw annotation) triple."""
    seen = set()
    counts = Counter()
    patterns = Counter()
    by_object = defaultdict(lambda: {arm: [] for arm in ARMS})
    for row in records:
        key = row["image"], row["raw_id"]
        token = row["segment"], *key
        if token in seen:
            raise ValueError("Repeated exposure of the same object in one pass")
        seen.add(token)
        history = by_object[key]
        flags = []
        for arm in ARMS:
            value = row[arm][field]
            if not math.isfinite(value) or value < 0:
                raise ValueError("Missing or invalid supervision")
            flags.append("1" if value else "0")
            if value:
                counts[arm] += 1
                history[arm].append(row["batch"])
        patterns["".join(flags)] += 1

    comparisons = {}
    for ref in ("full", "always"):
        old, new = ARMS.index(ref), ARMS.index("delayed")
        gain = sum(n for bits, n in patterns.items() if bits[old] == "0" and bits[new] == "1")
        loss = sum(n for bits, n in patterns.items() if bits[old] == "1" and bits[new] == "0")
        previous = [v[ref] for v in by_object.values() if v[ref]]
        common = [(v[ref], v["delayed"]) for v in by_object.values() if v[ref] and v["delayed"]]
        comparisons[ref] = dict(
            gained=gain,
            lost=loss,
            retained=counts[ref] - loss,
            fewer_exposures=sum(len(v["delayed"]) < len(v[ref]) for v in by_object.values()),
            never_recovered=len(previous) - len(common),
            later_first=sum(min(y) > min(x) for x, y in common),
        )
    extra = counts["always"] - counts["full"]
    return dict(
        exposures=len(seen),
        unique=len(by_object),
        supported={a: counts[a] for a in ARMS},
        ever={a: sum(bool(v[a]) for v in by_object.values()) for a in ARMS},
        frequency={
            a: dict(Counter(len(v[a]) for v in by_object.values())) for a in ARMS
        },
        patterns=dict(patterns),
        delayed_vs=comparisons,
        additional_retained=(counts["delayed"] - counts["full"]) / extra if extra > 0 else None,
    )


def paired_amplitudes(records):
    """Only compare clipped gradients with a valid window in all three arms."""
    common = [r for r in records if all(r[a]["post_raise_l1"] is not None for a in ARMS)]
    for row in common:
        if not all(
            math.isfinite(row[a]["post_raise_l1"]) and row[a]["post_raise_l1"] >= 0
            for a in ARMS
        ):
            raise ValueError("Invalid gradient amplitude")
    totals = {a: math.fsum(r[a]["post_raise_l1"] for r in common) for a in ARMS}
    extra = totals["always"] - totals["full"]
    return dict(
        common=len(common),
        excluded=len(records) - len(common),
        post=totals if common else None,
        delayed_minus_always=totals["delayed"] - totals["always"] if common else None,
        relative_to_always=totals["delayed"] / totals["always"] if totals["always"] else None,
        additional_retained=(totals["delayed"] - totals["full"]) / extra if extra > 0 else None,
    )


def conflict_pairs(windows, key):
    """Keep absent, zero and nonfinite probes out of every comparison denominator."""
    paths = [{a: w[a]["mixed"]["source_conflicts"][key] for a in ARMS} for w in windows]
    common = [p for p in paths if all(p[a]["status"] == "ok" for a in ARMS)]
    result = dict(total=len(paths), common=len(common))
    for a in ARMS:
        result[a] = dict(
            statuses=dict(Counter(p[a]["status"] for p in paths)),
            negative=sum(p[a]["cosine"] < 0 for p in common),
            strong=sum(p[a]["projection"] < -1 for p in common),
        )
    for ref in ("full", "always"):
        result["vs_" + ref] = dict(
            new=sum(p["delayed"]["projection"] < -1 <= p[ref]["projection"] for p in common),
            gone=sum(p[ref]["projection"] < -1 <= p["delayed"]["projection"] for p in common),
        )
    return result
