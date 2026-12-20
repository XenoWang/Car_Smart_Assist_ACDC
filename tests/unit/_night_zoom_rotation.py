"""Paired measurements for the four independent safe-zoom replays."""

import math
from collections import Counter, defaultdict

ARMS = ("full", "always", "delayed", "rotating")
REFERENCES = ARMS[:-1]


def _retained(values):
    extra = values["always"] - values["full"]
    return (values["rotating"] - values["full"]) / extra if extra > 0 else None


def supervision(rows, field):
    """Pair individual exposures before aggregating by original annotation."""
    if field not in {"positive", "up"}:
        raise ValueError("Expected positive or up")
    history = defaultdict(lambda: {a: [] for a in ARMS})
    seen, patterns = set(), Counter()
    for r in rows:
        key = r["image"], r["raw_id"]
        identity = r["segment"], *key
        if identity in seen:
            raise ValueError("Repeated exposure within one pass")
        seen.add(identity)
        flags = []
        item = history[key]
        for a in ARMS:
            count = r[a][field]
            if count < 0 or not math.isfinite(count):
                raise ValueError("Invalid supervision count")
            flags.append("1" if count else "0")
            if count:
                item[a].append(r["batch"])
        patterns["".join(flags)] += 1

    totals = {a: sum(len(v[a]) for v in history.values()) for a in ARMS}
    comparisons = {}
    for index, ref in enumerate(REFERENCES):
        losses = sum(n for p, n in patterns.items() if p[index] == "1" and p[-1] == "0")
        pairs = [(v[ref], v["rotating"]) for v in history.values()]
        shifts = [min(new) - min(old) for old, new in pairs if old and new]
        comparisons[ref] = dict(
            retained=totals[ref] - losses,
            lost=losses,
            gained=totals["rotating"] - totals[ref] + losses,
            fewer_exposures=sum(len(new) < len(old) for old, new in pairs),
            never_recovered=sum(bool(old) and not new for old, new in pairs),
            earlier_first=sum(d < 0 for d in shifts),
            later_first=sum(d > 0 for d in shifts),
            common_first=len(shifts),
        )
    baseline = {}
    for index, arm in enumerate(ARMS[1:], 1):
        # Keep the losses of the P1-only baseline visible even at net gain.
        lost = sum(n for p, n in patterns.items() if p[0] == "1" and p[index] == "0")
        baseline[arm] = dict(
            retained=totals["full"] - lost,
            lost=lost,
            gained=totals[arm] - totals["full"] + lost,
            never_recovered=sum(bool(v["full"]) and not v[arm] for v in history.values()),
        )
    return dict(
        baseline=baseline,
        exposures=len(seen),
        unique=len(history),
        patterns=dict(patterns),
        supported=totals,
        ever={a: sum(bool(v[a]) for v in history.values()) for a in ARMS},
        frequency={a: dict(Counter(len(v[a]) for v in history.values())) for a in ARMS},
        rotating_vs=comparisons,
        additional_retained=_retained(totals),
    )


def amplitudes(rows):
    """Compare the same completed exposures, counting a measured zero as valid."""
    objects = defaultdict(lambda: {a: [] for a in ARMS})
    common = 0
    for row in rows:
        values = {a: row[a]["post_raise_l1"] for a in ARMS}
        if any(v is not None and (not math.isfinite(v) or v < 0) for v in values.values()):
            raise ValueError("Invalid clipped gradient")
        if None in values.values():
            continue
        common += 1
        obj = objects[row["image"], row["raw_id"]]
        for a, value in values.items():
            obj[a].append(value)
    by_object = [{a: math.fsum(v[a]) for a in ARMS} for v in objects.values()]
    totals = {a: math.fsum(obj[a] for obj in by_object) for a in ARMS}
    comparisons = {}
    for ref in REFERENCES:
        supported = [v for v in by_object if v[ref] > 0]
        comparisons[ref] = dict(
            positive_reference=len(supported),
            below_half=sum(obj["rotating"] < obj[ref] / 2 for obj in supported),
            lost_all=sum(obj["rotating"] == 0 for obj in supported),
            difference=totals["rotating"] - totals[ref] if common else None,
            relative=totals["rotating"] / totals[ref] if totals[ref] else None,
        )
    existing = [v for v in by_object if v["full"] > 0]
    return dict(
        existing_count=len(existing),
        existing_post={a: math.fsum(v[a] for v in existing) for a in ARMS} if existing else None,
        existing_below_half={
            a: sum(v[a] < v["full"] / 2 for v in existing) for a in ARMS[1:]
        },
        common=common,
        excluded=len(rows) - common,
        post=totals if common else None,
        rotating_vs=comparisons,
        additional_retained=_retained(totals),
    )


def conflicts(windows, key):
    """Locate transitions on the intersection of valid windows in all four arms."""
    if len({w["start"] for w in windows}) != len(windows):
        raise ValueError("Duplicate window")
    common = []
    statuses = {a: Counter() for a in ARMS}
    for w in windows:
        probes = {a: w[a]["mixed"]["source_conflicts"][key] for a in ARMS}
        for a, p in probes.items():
            statuses[a][p["status"]] += 1
            if p["status"] == "ok" and not all(
                math.isfinite(p[k]) for k in ("cosine", "projection")
            ):
                raise ValueError("Non-finite valid probe")
        if all(p["status"] == "ok" for p in probes.values()):
            common.append((w["start"], probes))

    strong = {a: {i for i, p in common if p[a]["projection"] < -1} for a in ARMS}
    report = dict(total=len(windows), common=len(common))
    for a in ARMS:
        report[a] = dict(
            statuses=dict(statuses[a]),
            negative=sum(p[a]["cosine"] < 0 for _, p in common),
            strong=len(strong[a]),
        )
    for ref in REFERENCES:
        report["vs_" + ref] = dict(
            new=sorted(strong["rotating"] - strong[ref]),
            gone=sorted(strong[ref] - strong["rotating"]),
            retained=sorted(strong[ref] & strong["rotating"]),
        )
    return report
