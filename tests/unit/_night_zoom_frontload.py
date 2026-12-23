"""Paired statistics and per-image budget checks for the five frozen replays."""

import math
from collections import Counter, defaultdict

ARMS = ("full", "always", "delayed", "rotating", "frontload")
REFERENCES = ARMS[:-1]
MATCHED = ("rotating", "frontload")


def equal_budget(events, plan):
    """Audit actual crops and pixel digests, including every unselected eligible slot."""
    by_image = defaultdict(dict)
    for e in events:
        name, segment = e["image"], e["segment"]
        if name not in plan or segment in by_image[name]:
            raise ValueError("Unknown or repeated eligible image")
        by_image[name][segment] = e
    if not plan or by_image.keys() != plan.keys():
        raise ValueError("Incomplete eligibility coverage")
    schedules = {}
    for name, passes in by_image.items():
        if passes.keys() != {0, 1, 2, 3}:
            raise ValueError("Missing replay pass")
        views = {(tuple(e["crop"]), e["always"]) for e in passes.values()}
        if len(views) != 1 or not passes[0]["always"]:
            raise ValueError("View changed between passes")
        schedule = {}
        for arm in MATCHED:
            used = [i for i in range(4) if passes[i][arm] is not None]
            if used != [0 if arm == "frontload" else plan[name], 3]:
                raise ValueError("Wrong image or pass for equal exposure")
            if any(passes[i][arm] != passes[i]["always"] for i in used):
                raise ValueError("Actual crop pixels differ from the safe view")
            first, last = (passes[i]["phase"] for i in used)
            if first not in ("warmup", "crossing") or last not in ("steady", "tail"):
                raise ValueError("Exposure on the wrong side of warmup")
            schedule[arm] = [passes[i]["batch"] for i in used]
        schedules[name] = schedule
    return schedules


def _increment(values):
    gain = values["always"] - values["full"]
    if gain <= 0:
        return {arm: None for arm in ARMS[2:]}
    return {arm: (values[arm] - values["full"]) / gain for arm in ARMS[2:]}


def supervision(rows, field):
    """Separate slot turnover, per-object frequency and timing of first support."""
    if field not in ("positive", "up"):
        raise ValueError("Invalid supervision field")
    seen = set()
    supported = {a: set() for a in ARMS}
    history = defaultdict(lambda: {a: [] for a in ARMS})
    for row in rows:
        key = row["image"], row["raw_id"]
        token = (*key, row["segment"])
        if token in seen:
            raise ValueError("Duplicate exposure")
        seen.add(token)
        item = history[key]
        for a in ARMS:
            count = row[a][field]
            if not math.isfinite(count) or count < 0:
                raise ValueError("Invalid supervision count")
            if count:
                supported[a].add(token)
                item[a].append(row["batch"])

    def compare(arm, ref):
        old, new = supported[ref], supported[arm]
        common = [v for v in history.values() if v[arm] and v[ref]]
        shifts = [min(v[arm]) - min(v[ref]) for v in common]
        return dict(
            retained=len(old & new),
            gained=len(new - old),
            lost=len(old - new),
            never_recovered=sum(bool(v[ref]) and not v[arm] for v in history.values()),
            fewer=sum(len(v[arm]) < len(v[ref]) for v in history.values()),
            more=sum(len(v[arm]) > len(v[ref]) for v in history.values()),
            earlier_first=sum(delta < 0 for delta in shifts),
            later_first=sum(delta > 0 for delta in shifts),
            common_first=len(common),
        )

    counts = {a: len(hits) for a, hits in supported.items()}
    return dict(
        unique=len(history),
        exposures=len(seen),
        supported=counts,
        ever={a: sum(bool(v[a]) for v in history.values()) for a in ARMS},
        frequency={a: dict(Counter(len(v[a]) for v in history.values())) for a in ARMS},
        baseline={a: compare(a, "full") for a in ARMS[1:]},
        frontload_vs={ref: compare("frontload", ref) for ref in REFERENCES},
        additional_retained=_increment(counts),
    )


def amplitudes(rows):
    """Compare complete matched observations. A measured zero is not a missing window."""
    grouped = defaultdict(lambda: {a: [] for a in ARMS})
    common = 0
    for row in rows:
        values = {a: row[a]["post_raise_l1"] for a in ARMS}
        if any(x is not None and (x < 0 or not math.isfinite(x)) for x in values.values()):
            raise ValueError("Invalid gradient amplitude")
        if None in values.values():
            continue
        common += 1
        item = grouped[row["image"], row["raw_id"]]
        for a, value in values.items():
            item[a].append(value)
    objects = [{a: math.fsum(v[a]) for a in ARMS} for v in grouped.values()]
    totals = {a: math.fsum(v[a] for v in objects) for a in ARMS}
    existing = [v for v in objects if v["full"] > 0]
    pairs = {}
    for ref in REFERENCES:
        previous = [v for v in objects if v[ref] > 0]
        pairs[ref] = dict(
            positive_reference=len(previous),
            below_half=sum(v["frontload"] < v[ref] / 2 for v in previous),
            lost_all=sum(v["frontload"] == 0 for v in previous),
            difference=totals["frontload"] - totals[ref] if common else None,
            relative=totals["frontload"] / totals[ref] if totals[ref] else None,
        )
    return dict(
        common=common,
        excluded=len(rows) - common,
        post=totals if common else None,
        existing_count=len(existing),
        existing_post={a: math.fsum(v[a] for v in existing) for a in ARMS} if existing else None,
        existing_below_half={a: sum(v[a] < v["full"] / 2 for v in existing) for a in ARMS[1:]},
        frontload_vs=pairs,
        additional_retained=_increment(totals),
    )


def conflicts(windows, key):
    """Compare the same valid accumulation windows, preserving identity even at equal counts."""
    if len({w["start"] for w in windows}) != len(windows):
        raise ValueError("Duplicate window")
    common = []
    statuses = {a: Counter() for a in ARMS}
    for w in windows:
        probes = {a: w[a]["mixed"]["source_conflicts"][key] for a in ARMS}
        for arm, p in probes.items():
            statuses[arm][p["status"]] += 1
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
            new=sorted(strong["frontload"] - strong[ref]),
            gone=sorted(strong[ref] - strong["frontload"]),
            retained=sorted(strong[ref] & strong["frontload"]),
        )
    return report
