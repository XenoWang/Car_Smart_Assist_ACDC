"""GT-level first-loss composition with explicit denominators and common support."""

from collections import Counter, defaultdict
from math import isclose, isfinite
from statistics import mean

from _detection_attrition import STAGES


def _check(rows):
    if len({(r["image"], r["raw_id"]) for r in rows}) != len(rows):
        raise ValueError("Repeated ground truth")
    for r in rows:
        if r["stage"] not in STAGES or not r["group"]:
            raise ValueError("Unknown stage or recording")
        if not isfinite(r["area960"]) or r["area960"] <= 0 or r["pair_count"] < 0:
            raise ValueError("Invalid size or neighbor count")


def summarize(rows, grouping="group"):
    """Rates in all targets, in survivors entering each gate, and per recording."""
    _check(rows)
    groups = defaultdict(Counter)
    for row in rows:
        groups[row[grouping]][row["stage"]] += 1
    n = len(rows)
    left = n
    totals = {}
    for stage in STAGES:
        count = sum(g[stage] for g in groups.values())
        totals[stage] = dict(
            count=count,
            entered=left,
            conditional=count / left if left else None,
            rate=count / n if n else None,
            equal_group=mean(g[stage] / g.total() for g in groups.values()) if groups else None,
        )
        left -= count
    if left:
        raise ValueError("Incomplete stage partition")
    return dict(n=n, groups=len(groups), stages=totals)


def standardized(left, right):
    """Class-specific overlap weighting by reference area and cross-class intersection.

    Do not pool candidates or treat non-overlapping cells as zero-rate observations.
    The step contributions are differences in unconditional first-loss proportions.
    """
    _check(left + right)
    if len({r["class_id"] for r in left + right}) > 1:
        raise ValueError("Do not blend target classes")
    cells = defaultdict(lambda: (Counter(), Counter()))
    for side, rows in enumerate((left, right)):
        for r in rows:
            band = sum(r["area960"] >= cut for cut in (256, 1024, 4096))
            cells[band, r["pair_count"] > 0][side][r["stage"]] += 1
    weights = [min(a.total(), b.total()) for a, b in cells.values()]
    denominator = sum(weights)
    comparison = {}
    for stage in STAGES:
        rates = [
            sum(weight * pair[i][stage] / pair[i].total()
                for weight, pair in zip(weights, cells.values(), strict=True) if weight) / denominator
            if denominator else None
            for i in range(2)
        ]
        comparison[stage] = dict(
            left=rates[0], right=rates[1],
            delta=rates[1] - rates[0] if denominator else None,
        )
    if denominator and not isclose(sum(v["delta"] for v in comparison.values()), 0.0, abs_tol=1e-12):
        raise ValueError("Non-additive composition")
    return dict(
        weight=denominator,
        left_n=len(left), right_n=len(right),
        left_supported=sum(a.total() for a, b in cells.values() if b.total()),
        right_supported=sum(b.total() for a, b in cells.values() if a.total()),
        cells=[dict(band=k[0], overlap=k[1], left=dict(a), right=dict(b),
                    weight=min(a.total(), b.total())) for k, (a, b) in sorted(cells.items())],
        stages=comparison,
    )


def compare_domains(rows):
    _check(rows)
    if {r["source"] for r in rows} != {"acdc", "bdd"} or {r["class_id"] for r in rows} != {3, 6}:
        raise ValueError("Expected two training sources and both classes")
    output = {}
    for c in (3, 6):
        local = [r for r in rows if r["class_id"] == c and r["source"] == "acdc"]
        external = [r for r in rows if r["class_id"] == c and r["source"] == "bdd"]
        night = [r for r in local if r["condition"] == "night"]
        rest = [r for r in external if not r["selected"]]
        samples = dict(
            acdc=local, acdc_night=night, acdc_non_night=[r for r in local if r["condition"] != "night"],
            bdd=external, bdd_selected=[r for r in external if r["selected"]], bdd_rest=rest,
        )
        output[str(c)] = dict(
            samples={k: summarize(v) for k, v in samples.items()},
            bdd_prefix=summarize(external, "prefix"),
            all_vs_bdd=standardized(local, external),
            night_vs_bdd=standardized(night, external),
            night_vs_rest=standardized(night, rest),
            bdd_visibility=standardized(
                [r for r in external if r["occluded"] is False and r["truncated"] is False],
                [r for r in external if r["occluded"] is True and r["truncated"] is False],
            ),
        )
    return output
