"""Common-denominator supervision and protection diagnostics for three frozen views."""

from collections import Counter, defaultdict
from math import fsum, isclose, isfinite, sqrt
from statistics import median

from _night_guard_gradient import identity, single_outcome, transitions
from _night_triple_views import ARMS, GUARD, PAIRS, STEPPED, pair_name

COUNTS = (
    "centers", "shortlist", "wins", "losses", "lost_all_candidates", "assigned", "positive",
    "up", "prob_zero", "native_zero", "p1_nonzero", "rounded", "grad_zero",
    "nonzero_ref_to_zero", "backward_lost_up", "cast_lost_up", "cast_gained_up",
)


def precision_events(points):
    """Use only owned, positive GT points. Compare all stages before aggregating."""
    lost, gained, rounded, zeros, up = 0, 0, 0, 0, 0
    for p in points:
        probability, score, target, observed = (p[k] for k in ("prob", "soft", "bce", "grad"))
        if not (0 <= probability <= 1 and 0 < score <= 1 and 0 <= target <= 1
                and isfinite(observed)):
            raise ValueError("Invalid positive observation")
        before, after = probability < score, probability < target
        lost += int(before and not after)
        gained += int(after and not before)
        rounded += int(target == 0)
        zeros += int(observed == 0)
        up += int(observed < 0)
    return dict(cast_lost_up=lost, cast_gained_up=gained, rounded=rounded, grad_zero=zeros, up=up)


def compare_strength(rows, common, totals, left, right):
    per_label = defaultdict(list)
    for r in rows:
        per_label[identity(r)].append(r)
    complete = [
        batch for batch in per_label.values()
        if all(r[a]["post"] is not None for r in batch for a in ARMS)
    ]
    strengths = [
        (fsum(r[left]["post"] for r in batch), fsum(r[right]["post"] for r in batch))
        for batch in complete
    ]
    result = dict(
        transfers={k: transitions(rows, left, right, k) for k in ("assigned", "positive", "up")},
        complete=len(complete), missing=len(per_label)-len(complete),
        stronger=sum(x < y for x, y in strengths), weaker=sum(y < x for x, y in strengths),
        below_half=sum(y < x/2 for x, y in strengths),
        lost_all_up=sum(x > 0 and y == 0 for x, y in strengths),
        gained_up=sum(x == 0 and y > 0 for x, y in strengths),
        delta=None,
    )
    if common:
        pre = fsum(
            (r[right]["raise_l1"]-r[left]["raise_l1"])*(r[left]["clip"]+r[right]["clip"])/2
            for r in common
        )
        clip = fsum(
            (r[right]["clip"]-r[left]["clip"])*(r[left]["raise_l1"]+r[right]["raise_l1"])/2
            for r in common
        )
        diff = totals[right]["post"] - totals[left]["post"]
        if not isclose(pre+clip, diff, abs_tol=1e-10, rel_tol=1e-8):
            raise ValueError("Unreconciled change in clipped upward signal")
        result["delta"] = dict(post=diff, pre_effect=pre, clip_effect=clip)
    return result


def supervision(rows):
    """Per-arm raw counts, paired changes and three-way comparable clipped totals."""
    keys = {(*identity(r), r["segment"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Repeated exposure")
    common = [r for r in rows if all(r[a]["post"] is not None for a in ARMS)]
    out = dict(exposures=len(rows), distinct=len({k[:2] for k in keys}),
               common=len(common), excluded=len(rows)-len(common))
    for a in ARMS:
        values = [r[a] for r in rows]
        valid = [v for v in values if v["post"] is not None]
        out[a] = dict(
            valid=len(valid), own_post=fsum(v["post"] for v in valid) if valid else None,
            positive_exposures=sum(bool(v["positive"]) for v in values),
            up_exposures=sum(bool(v["up"]) for v in values),
            positive_unique=len({identity(r) for r in rows if r[a]["positive"]}),
            up_unique=len({identity(r) for r in rows if r[a]["up"]}),
            stages=dict(Counter(v["stage"] for v in values)),
            single_outcomes=dict(Counter(single_outcome(v) for v in values)),
            **{k: sum(v.get(k, 0) for v in values) for k in COUNTS},
            mass=fsum(v["mass"] for v in values), pre=fsum(v["raise_l1"] for v in values),
            lower=fsum(v["lower_l1"] for v in values),
            loc_l2=sqrt(fsum(v["loc_sq"] for v in values)),
            common_pre=fsum(r[a]["raise_l1"] for r in common) if common else None,
            post=fsum(r[a]["post"] for r in common) if common else None,
            post_lower=fsum(r[a]["lower_l1"]*r[a]["clip"] for r in common) if common else None,
            post_loc_l2=sqrt(fsum(r[a]["loc_sq"]*r[a]["clip"]**2 for r in common)) if common else None,
            existing={ref: {k: transitions(rows, ref, a, k) for k in ("positive", "up")}
                      for ref in ("full", "frontload")},
        )
    out["pairs"] = {
        pair_name(x, y): compare_strength(rows, common, out, x, y) for x, y in PAIRS
    }
    return out


def classify_effect(trace, slot, window, pair):
    """A held image can still be affected by its batch denominator or the window clip."""
    if slot in trace["different"][pair]:
        return "view"
    if trace["different"][pair]:
        return "other_slot"
    return "other_batch" if window["different"][pair] else "other_window"


def background(windows, traces):
    """Exclude invalid windows for all arms. Partition by actual fifth-vs-sixth changes."""
    table = defaultdict(Counter)
    valid = 0
    for w in windows:
        if any(w[a]["mixed"]["status"] != "ok" for a in ARMS):
            continue
        valid += 1
        for t in traces[w["start"]:w["end"]+1]:
            for a in ARMS:
                factor = w[a]["mixed"]["factor"]
                for entry in t[a]["background_zones"]:
                    effect = classify_effect(t, entry["slot"], w, pair_name(GUARD, STEPPED))
                    for cls, zones in entry["values"].items():
                        for zone, v in zones.items():
                            for kind in ("all", effect):
                                k = ".".join((w["phase"], kind, entry["source"], cls, zone, a))
                                table[k].update(exposures=1, count=v["count"], zeros=v["zeros"],
                                                pre=v["l1"], post=v["l1"]*factor)
    for key, amounts in table.items():
        if ".all." in key:
            for k in ("exposures", "count", "zeros", "pre", "post"):
                parts = [table.get(key.replace(".all.", "." + v + "."), {}).get(k, 0)
                         for v in ("view", "other_slot", "other_batch", "other_window")]
                if not isclose(fsum(parts), amounts[k], rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError("Background partition mismatch")
        for k in ("pre", "post"):
            amounts[k+"_per_million"] = amounts[k]*1e6/amounts["count"] if amounts["count"] else None
    return dict(common_windows=valid, excluded=len(windows)-valid, groups=dict(table))


def road(windows, metric, stage):
    """Absolute norms include no-extra windows. Ratios need six paths and three references."""
    observable = {a: set() for a in ARMS}
    with_ref = {a: set() for a in ARMS}
    indexed = {w["start"]: w for w in windows}
    if len(indexed) != len(windows):
        raise ValueError("Duplicate window")
    for start, w in indexed.items():
        if not w["road"]:
            continue
        for arm in ARMS:
            mixed, reference = w[arm]["mixed"], w[arm]["original"]
            if mixed["status"] != "ok" or stage not in mixed:
                continue
            observable[arm].add(start)
            if (w["extra_slots"] and reference["status"] == "ok" and stage in reference
                    and reference[stage][metric] > 0):
                with_ref[arm].add(start)
    absolute = sorted(set.intersection(*observable.values()))
    relative = sorted(set.intersection(*with_ref.values()))
    result = dict(total=len(windows), absolute_common=len(absolute), ratio_common=len(relative))
    ratios, weak = {}, {}
    for a in ARMS:
        totals = [indexed[i][a]["mixed"][stage][metric] for i in absolute]
        ratios[a] = {
            i: indexed[i][a]["mixed"][stage][metric]/indexed[i][a]["original"][stage][metric]
            for i in relative
        }
        weak[a] = {i for i, r in ratios[a].items() if r < .5}
        result[a] = dict(
            absolute_valid=len(observable[a]), ratio_valid=len(with_ref[a]),
            absolute_sum=fsum(totals) if totals else None,
            median=median(ratios[a].values()) if relative else None,
            below_half=sorted(weak[a]), above_double=sorted(i for i in relative if ratios[a][i] > 2),
        )
    result["pairs"] = {}
    for a, b in PAIRS:
        weaker = {i for i in absolute
                  if indexed[i][b]["mixed"][stage][metric] < indexed[i][a]["mixed"][stage][metric]}
        result["pairs"][pair_name(a, b)] = dict(
            new=sorted(weak[b]-weak[a]), gone=sorted(weak[a]-weak[b]),
            weaker=sorted(weaker),
            ratio_up_absolute_down=[i for i in relative if i in weaker and ratios[a][i] < ratios[b][i]],
        )
    return result


def conflicts(windows, probe):
    table = {w["start"]: {a: w[a]["mixed"]["source_conflicts"][probe] for a in ARMS}
             for w in windows}
    if len(table) != len(windows):
        raise ValueError("Duplicate window")
    common = [i for i, items in table.items() if all(v["status"] == "ok" for v in items.values())]
    out = dict(total=len(windows), common=len(common))
    strong = {}
    for a in ARMS:
        if any(not isfinite(table[i][a][k]) for i in common for k in ("cosine", "projection")):
            raise ValueError("Undefined source alignment")
        strong[a] = {i for i in common if table[i][a]["projection"] < -1}
        out[a] = dict(
            statuses=dict(Counter(v[a]["status"] for v in table.values())),
            strong=sorted(strong[a]), negative=sum(table[i][a]["cosine"] < 0 for i in common),
            median=median(table[i][a]["cosine"] for i in common) if common else None,
        )
    out["pairs"] = {pair_name(a, b): dict(new=sorted(strong[b]-strong[a]),
                                           gone=sorted(strong[a]-strong[b])) for a, b in PAIRS}
    return out


def clipping(windows):
    report = {}
    for path in ("mixed", "original"):
        common = [w for w in windows if all(w[a][path]["status"] == "ok" for a in ARMS)]
        group = dict(common=len(common), total=len(windows))
        for a in ARMS:
            values = [w[a][path] for w in windows]
            group[a] = dict(
                statuses=dict(Counter(v["status"] for v in values)),
                bad_probes=sum(v["bad_probe"] for v in values),
                scales=sorted({v["scale"] for v in values}),
                clipped=sum(w[a][path]["factor"] < 1 for w in common),
                median_norm=median(w[a][path]["norm"] for w in common) if common else None,
                median_factor=median(w[a][path]["factor"] for w in common) if common else None,
            )
        group["pairs"] = {}
        for a, b in PAIRS:
            shifts = {w["start"]: w[b][path]["factor"]-w[a][path]["factor"] for w in common}
            group["pairs"][pair_name(a, b)] = dict(
                smaller=sorted(i for i, d in shifts.items() if d < 0),
                larger=sorted(i for i, d in shifts.items() if d > 0),
            )
        report[path] = group
    return report
