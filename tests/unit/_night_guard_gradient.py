"""Paired supervision accounting for two independently differentiated night views."""

from collections import Counter, defaultdict
from math import floor, fsum, isclose, isfinite, sqrt
from statistics import median

FALLBACK, GUARD = ARMS = ("to1_25", "guarded")
ORDER = (42, 43, 44, 42)


def identity(row):
    return row["image"], row["raw_id"]


def tiny(row):
    return row["category"] in (0, 5) and row["raw_area"] < 64


def single_center(rows, row, view):
    """Find the unique interior point and all other raw labels containing it."""
    item = row[view]
    if sum(item["effective"]) != 1:
        return None
    level = item["effective"].index(1)
    stride = (8, 16, 32)[level]
    half = stride // 2
    x, y, _, _ = item["decoded"]
    # First lattice coordinate strictly beyond the low edge.
    cx = half + stride * (floor((x + 1e-9 - half) / stride) + 1)
    cy = half + stride * (floor((y + 1e-9 - half) / stride) + 1)
    inside = []
    for other in rows:
        box = other[view]["decoded"]
        if box is None:
            continue
        l, t, r, b = box
        if l + 1e-9 < cx < r - 1e-9 and t + 1e-9 < cy < b - 1e-9:
            inside.append(other["raw_id"])
    if row["raw_id"] not in inside:
        raise ValueError("Single center outside its decoded box")
    inside.remove(row["raw_id"])
    return dict(stride=stride, xy=[cx, cy], shared=sorted(inside))


def populations(rows):
    """Freeze overlapping cohorts from geometry alone, before looking at scores."""
    by_image = defaultdict(list)
    for r in rows:
        by_image[r["image"]].append(r)
    groups = defaultdict(set)
    single = {}
    for r in rows:
        key = identity(r)
        if key in groups["eight"]:
            raise ValueError("Duplicate raw identity")
        groups["eight"].add(key)
        before, after = (sum(r[a]["effective"]) for a in ARMS)
        if r["veto"]:
            groups["veto_frame"].add(key)
            if 0 < after < before:
                groups["neighbors"].add(key)
        if before == 1:
            groups["single_before_all"].add(key)
        if after == 1:
            groups["single_all"].add(key)
            single[key] = single_center(by_image[r["image"]], r, GUARD)
        if not tiny(r):
            continue
        groups["tiny"].add(key)
        if not sum(r["safe3"]["effective"]) and before and after:
            groups["recovered"].add(key)
        if not before and after:
            groups["rescued"].add(key)
        if before == 1:
            groups["single_before"].add(key)
        if after == 1:
            groups["single"].add(key)
            if single[key]["shared"]:
                groups["shared"].add(key)
        if not after:
            groups["empty"].add(key)
    return dict(groups), single


def point_owner(point, raw_ids, events, raw_id):
    """Translate the actual loaded winner back to a raw identity, even after filtering."""
    winner = point["winner"]
    if winner is not None:
        if not 0 <= winner < len(raw_ids):
            raise ValueError("Invalid loaded winner")
        winner = raw_ids[winner]
    event = next((e for e in events if e["anchor"] == point["anchor"]), None)
    if event is not None:
        if event["winner"] != winner or point["shortlisted"] != (raw_id in event["entrants"]):
            raise ValueError("Wrong contest or owner")
    elif point["shortlisted"] != (winner == raw_id):
        raise ValueError("Missing contest for a displaced candidate")
    return dict(point, winner=winner, entrants=event["entrants"] if event else (
        [] if winner is None else [winner]
    ))


def validate_dose(batches, expected, *, arms=ARMS, sequence=ORDER):
    """Verify actual slots and pixels per image, including full-image and empty-label views."""
    seen = set()
    counts = {a: [0] * 4 for a in arms}
    for t in batches:
        seg = t["segment"]
        if len(sequence) != 4 or not 0 <= seg < 4 or t["seed"] != sequence[seg]:
            raise ValueError("Invalid pass identity")
        enabled = seg == 0 or t["phase"] in ("steady", "tail")
        slots = {j for j, image in enumerate(t["items"]) if image in expected}
        for j in slots:
            key = t["items"][j], seg
            if key in seen:
                raise ValueError("Repeated night image within a pass")
            seen.add(key)
        for a in arms:
            views = t[a]["views"]
            if set(views) != {str(j) for j in slots} or t[a]["enabled"] != enabled:
                raise ValueError("Unmatched slots or early release")
            for j in slots:
                image = t["items"][j]
                ref = expected[image]
                plan = ref[a if enabled else "whole"]
                actual = views[str(j)]
                if t["fingerprints"][j] != ref["input_sha256"] or any(
                    actual[k] != plan[k] for k in ("scale", "offset", "pixel_sha256")
                ):
                    raise ValueError("Wrong view for this exposure")
                counts[a][seg] += int(actual["scale"] != 1)
    if seen != {(image, seg) for image in expected for seg in range(4)}:
        raise ValueError("Missing night exposure")
    return counts


def attach_windows(records, windows, *, arms=ARMS):
    """Keep each path's true factor. Excluded windows never contribute a synthetic zero."""
    lookup = {}
    for w in windows:
        for i in range(w["start"], w["end"] + 1):
            if i in lookup:
                raise ValueError("Ambiguous window")
            lookup[i] = w
    for row in records:
        window = lookup.get(row["batch"])
        if window is None and row["phase"] != "tail":
            raise ValueError("Missing complete window")
        if window is not None and window["phase"] != row["phase"]:
            raise ValueError("Wrong exposure phase")
        for a in arms:
            m = row[a]
            stream = window[a]["mixed"] if window else None
            factor = stream["factor"] if stream and stream["status"] == "ok" else None
            if factor is not None and not 0 <= factor <= 1:
                raise ValueError("Invalid clip factor")
            if not isfinite(m["raise_l1"]) or m["raise_l1"] < 0:
                raise ValueError("Invalid upward strength")
            m["clip"] = factor
            m["post"] = None if factor is None else m["raise_l1"] * factor


def paired_history(records, original, *, arms=ARMS):
    """Keep a complete, ordered history and independent old membership per exposure."""
    by_key = defaultdict(dict)
    for row in records:
        key, seg = identity(row), row["segment"]
        if key not in original or seg in by_key[key]:
            raise ValueError("Missing identity or repeated pass")
        h = original[key]
        if (h["batches"][seg], h["category"], h["source"], h["raw_area"]) != (
            row["batch"], row["category"], row["source"], row["raw_area"]
        ):
            raise ValueError("Historical membership mismatch")
        by_key[key][seg] = row
        for ref in ("full", "frontload"):
            row[ref] = {k: bool(h[ref][k][seg]) for k in ("positive", "up")}
    if by_key.keys() != original.keys():
        raise ValueError("Different raw populations")
    history = []
    for (image, i), passes in by_key.items():
        if set(passes) != set(range(4)):
            raise ValueError("Incomplete exposure history")
        rows = [passes[j] for j in range(4)]
        item = dict(image=image, raw_id=i, batches=[r["batch"] for r in rows])
        for a in arms:
            values = [r[a] for r in rows]
            post = [v["post"] for v in values]
            item[a] = dict(
                stages=[v["stage"] for v in values],
                **{k: [v.get(k, 0) for v in values] for k in (
                    "assigned", "positive", "up", "losses", "wins", "raise_l1", "clip", "post"
                )},
                cumulative=fsum(post) if None not in post else None,
            )
        history.append(item)
    return history


def transitions(rows, old, new, field):
    before = {(*identity(r), r["segment"]) for r in rows if r[old].get(field, 0)}
    after = {(*identity(r), r["segment"]) for r in rows if r[new].get(field, 0)}
    a, b = {x[:2] for x in before}, {x[:2] for x in after}
    return dict(
        old=len(before), new=len(after), gained=len(after - before), lost=len(before - after),
        retained=len(before & after), old_unique=len(a), new_unique=len(b),
        lost_unique=len(a - b), gained_unique=len(b - a),
        affected=len({x[:2] for x in before - after}),
    )


def single_outcome(item):
    """Classify one actual exposure without inferring a contest from overlap."""
    if item.get("centers") != 1:
        return "other_view"
    [point] = item["points"]
    if not point["entrants"]:
        return "no_candidate"
    if not item["assigned"]:
        return "lost_contest" if point["shortlisted"] else "not_shortlisted"
    if not item["positive"]:
        return "zero_score"
    if item["rounded"]:
        return "rounded_to_zero"
    return "up" if item["up"] else "positive_without_up"


def supervision(rows):
    """Contrast assigned anchors, positive labels, gradients and complete paired totals."""
    common = [r for r in rows if all(r[a]["post"] is not None for a in ARMS)]
    paired = defaultdict(list)
    for r in rows:
        paired[identity(r)].append(r)
    complete = [v for v in paired.values() if all(r[a]["post"] is not None for r in v for a in ARMS)]
    sums = [{a: fsum(r[a]["post"] for r in v) for a in ARMS} for v in complete]
    result = dict(
        exposures=len(rows), distinct=len(paired), common=len(common), excluded=len(rows)-len(common),
        by_gt=dict(comparable=len(sums), stronger=sum(t[GUARD] > t[FALLBACK] for t in sums),
                   weaker=sum(t[GUARD] < t[FALLBACK] for t in sums),
                   below_half=sum(t[GUARD] < .5*t[FALLBACK] for t in sums)),
        transfers={k: transitions(rows, FALLBACK, GUARD, k) for k in ("assigned", "positive", "up")},
    )
    for a in ARMS:
        result[a] = dict(
            stages=dict(Counter(r[a]["stage"] for r in rows)),
            single_outcomes=dict(Counter(single_outcome(r[a]) for r in rows)),
            **{k: sum(r[a].get(k, 0) for r in rows) for k in (
                "centers", "shortlist", "wins", "losses", "lost_all_candidates", "assigned",
                "positive", "rounded", "prob_zero", "grad_zero", "backward_lost_up", "up"
            )},
            mass=fsum(r[a]["mass"] for r in rows),
            pre=fsum(r[a]["raise_l1"] for r in rows),
            common_pre=fsum(r[a]["raise_l1"] for r in common) if common else None,
            post=fsum(r[a]["post"] for r in common) if common else None,
            lower=fsum(r[a]["lower_l1"] for r in rows),
            loc_l2=sqrt(fsum(r[a]["loc_sq"] for r in rows)),
            post_loc_l2=sqrt(fsum(r[a]["loc_sq"]*r[a]["clip"]**2 for r in common)) if common else None,
            existing={
                ref: {k: transitions(rows, ref, a, k) for k in ("positive", "up")}
                for ref in ("full", "frontload")
            },
        )
    if common:
        # Symmetric product decomposition. No denominator or clip from a historical arm.
        pre_effect = fsum((r[GUARD]["raise_l1"]-r[FALLBACK]["raise_l1"]) *
                          (r[GUARD]["clip"]+r[FALLBACK]["clip"])/2 for r in common)
        clip_effect = fsum((r[GUARD]["clip"]-r[FALLBACK]["clip"]) *
                           (r[GUARD]["raise_l1"]+r[FALLBACK]["raise_l1"])/2 for r in common)
        diff = result[GUARD]["post"] - result[FALLBACK]["post"]
        if not isclose(diff, pre_effect + clip_effect, abs_tol=1e-10, rel_tol=1e-8):
            raise ValueError("Unexplained clipped gradient difference")
        result["delta"] = dict(post=diff, pre_effect=pre_effect, clip_effect=clip_effect)
    else:
        result["delta"] = None
    return result


def background(windows, traces):
    """Partition common-window night backgrounds by actual decision and shared context."""
    groups = defaultdict(Counter)
    for w in windows:
        if any(w[a]["mixed"]["status"] != "ok" for a in ARMS):
            continue
        for t in traces[w["start"]:w["end"]+1]:
            for a in ARMS:
                factor = w[a]["mixed"]["factor"]
                for e in t[a]["background_zones"]:
                    j = e["slot"]
                    ref, guard = (t[arm]["views"][str(j)]["scale"] for arm in ARMS)
                    kind = "veto" if ref != guard else "zoom" if ref > 1 else "whole"
                    for cls, values in e["values"].items():
                        for zone, entry in values.items():
                            for label in ("all", kind):
                                key = ".".join((w["phase"], label, e["source"], cls, zone, a))
                                groups[key].update(exposures=1, count=entry["count"], zeros=entry["zeros"],
                                                   pre=entry["l1"], post=entry["l1"]*factor)
    for key, data in groups.items():
        if ".all." in key:
            for field, value in data.items():
                parts = [groups.get(key.replace(".all.", f".{label}."), {}).get(field, 0)
                         for label in ("veto", "zoom", "whole")]
                if not isclose(fsum(parts), value, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError("Background partition mismatch")
        for field in ("pre", "post"):
            data[field+"_per_million"] = data[field]*1e6/data["count"] if data["count"] else None
    return dict(groups)


def road(windows, metric, stage):
    """Separate absolute change on obstacle images from retention vs each no-extra path."""
    valid, ratios = [], []
    for w in windows:
        if not w["road"]:
            continue
        mixed = [w[a]["mixed"] for a in ARMS]
        if not all(p["status"] == "ok" and stage in p for p in mixed):
            continue
        valid.append(w)
        original = [w[a]["original"] for a in ARMS]
        if w["extra_slots"] and all(p["status"] == "ok" and stage in p and p[stage][metric] > 0
                                    for p in original):
            ratios.append(w)
    result = dict(total=len(windows), road=sum(bool(w["road"]) for w in windows),
                  absolute_common=len(valid), ratio_common=len(ratios))
    weak = {}
    for a in ARMS:
        factors = {w["start"]: w[a]["mixed"][stage][metric] / w[a]["original"][stage][metric]
                   for w in ratios}
        weak[a] = {k for k, v in factors.items() if v < .5}
        result[a] = dict(
            absolute_sum=fsum(w[a]["mixed"][stage][metric] for w in valid) if valid else None,
            median=median(factors.values()) if factors else None, below_half=len(weak[a]),
            above_double=sum(x > 2 for x in factors.values()), weak=sorted(weak[a]),
        )
    result.update(new=sorted(weak[GUARD]-weak[FALLBACK]), gone=sorted(weak[FALLBACK]-weak[GUARD]))
    return result


def conflicts(windows, probe):
    observations = {a: {} for a in ARMS}
    result = dict(total=len(windows))
    for w in windows:
        for a in ARMS:
            rec = w[a]["mixed"]["source_conflicts"][probe]
            if w["start"] in observations[a]:
                raise ValueError("Duplicate window")
            observations[a][w["start"]] = rec
    common = set.intersection(*({k for k, v in m.items() if v["status"] == "ok"}
                                for m in observations.values()))
    strong = {}
    for a, obs in observations.items():
        strong[a] = {k for k in common if obs[k]["projection"] < -1}
        result[a] = dict(
            statuses=dict(Counter(v["status"] for v in obs.values())),
            strong=sorted(strong[a]), negative=sum(obs[k]["cosine"] < 0 for k in common),
            median=median(obs[k]["cosine"] for k in common) if common else None,
        )
    return dict(result, common=len(common), new=sorted(strong[GUARD]-strong[FALLBACK]),
                gone=sorted(strong[FALLBACK]-strong[GUARD]))
