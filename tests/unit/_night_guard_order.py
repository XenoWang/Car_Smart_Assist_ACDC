"""Order-aware pairing and concentration analysis for frozen night supervision."""

from collections import Counter
from math import fsum, isclose, isfinite
from statistics import median

from _night_guard_gradient import identity
from _night_triple_views import ARMS, GUARD, PAIRS, STEPPED, pair_name
from _night_zoom_order import HISTORY, NEW, ORDERS, check_order, order_id

ORDER_KEYS = tuple(order_id(order) for order in ORDERS)
PRIMARY = pair_name(GUARD, STEPPED)


def fresh_orders(sequences):
    """Only the two reviewed orders can initiate fresh model calls."""
    orders = tuple(tuple(seq) for seq in sequences)
    if orders != NEW or HISTORY in orders:
        raise ValueError("Unexpected or repeated measured order")
    return orders


def align_reference(original, scheduled):
    """Bind per-image identities to independently recorded slots for the new order.

    The old P1 whole-image mask is invariant across passes. The old safe 3x
    frontload mask and batch numbers must come from this particular sequence.
    """
    mapped = {}
    for h in scheduled:
        k = identity(h)
        if k in mapped or k not in original:
            raise ValueError("Duplicate or missing original identity")
        old = original[k]
        if any(old[v] != h[v] for v in ("source", "category", "raw_area")):
            raise ValueError("Changed original annotation")
        if len(h["batches"]) != 4 or any(i//515 != seg for seg, i in enumerate(h["batches"])):
            raise ValueError("Wrong pass boundaries")
        for field in ("positive", "up"):
            full = old["full"][field]
            if len(full) != 4 or len(set(full)) != 1 or len(h["frontload"][field]) != 4:
                raise ValueError("Invalid historical membership")
        mapped[k] = dict(
            category=h["category"], raw_area=h["raw_area"], source=h["source"],
            batches=h["batches"],
            full={f: list(old["full"][f]) for f in ("positive", "up")},
            frontload={f: list(h["frontload"][f]) for f in ("positive", "up")},
        )
    if mapped.keys() != original.keys():
        raise ValueError("Missing historical identities")
    return mapped


def view_schedule(sequence, batches, width=515, release=1547):
    """Require one slot per image per pass, with actual batch size and ordered metadata."""
    check_order(sequence, batches, width)
    slots = {}
    populations = []
    for i, t in enumerate(batches):
        seg = t["segment"]
        on = seg == 0 or i >= release
        if t["enabled"] != on or any(t[a]["enabled"] != on for a in ARMS):
            raise ValueError("Wrong frontload or release boundary")
        items = t["items"]
        if not len(items) == len(t["fingerprints"]) == len(t["extra"]) == len(t["road"]):
            raise ValueError("Unpaired loader metadata")
        if len(populations) == seg:
            populations.append(set())
        night_slots = set(t[ARMS[0]]["views"])
        if len(night_slots) != t["night_slots"] or any(
            set(t[a]["views"]) != night_slots for a in ARMS
        ):
            raise ValueError("Mismatched night positions")
        if not night_slots <= {str(j) for j in range(len(items))}:
            raise ValueError("Night position outside the real batch")
        for j, image in enumerate(items):
            if image in populations[seg]:
                raise ValueError("Repeated image within one pass")
            populations[seg].add(image)
            views = {}
            if str(j) in night_slots:
                for a in ARMS:
                    v = t[a]["views"][str(j)]
                    views[a] = [v["scale"], v["offset"], v["pixel_sha256"]]
            slots[image, seg] = dict(
                batch=i, slot=j, size=len(items), window=t["window_start"], phase=t["phase"],
                image=image, segment=seg, input_sha256=t["fingerprints"][j],
                extra=t["extra"][j], road=t["road"][j], views=views,
            )
    if len(populations) != 4 or any(items != populations[0] for items in populations[1:]):
        raise ValueError("Changed image population")
    return slots


def match_slots(reference, current):
    """Batch position may move. Exposures, per-view pixels and labels may not."""
    if not reference or current.keys() != reference.keys():
        raise ValueError("Changed exposure population")
    result = []
    for k, old in reference.items():
        now = current[k]
        if any(old[f] != now[f] for f in
               ("image", "segment", "input_sha256", "extra", "road", "views")):
            raise ValueError("Changed view, source or loader fingerprint")
        if now["views"]:
            result.append(dict(
                **now, original_batch=old["batch"], original_slot=old["slot"],
                original_size=old["size"], original_window=old["window"],
                changed_size=old["size"] != now["size"],
            ))
    return result


def concentration(series):
    """Measure signed and absolute contributions on one common set of actual windows.

    A missing window is excluded, a measured zero remains in the denominator.
    Only remove an entire measured window from the sums. Do not reclip anything.
    """
    seen, valid = set(), []
    for start, left, right in series:
        if start in seen:
            raise ValueError("Duplicate window start")
        seen.add(start)
        if left is None or right is None:
            continue
        if not all(isfinite(v) and v >= 0 for v in (left, right)):
            raise ValueError("Invalid nonnegative strength")
        valid.append((start, left, right, right-left))
    out = dict(total=len(seen), common=len(valid), excluded=len(seen)-len(valid))
    if not valid:
        return dict(out, before=None, after=None, net=None, positive=None, negative=None,
                    absolute=None, peak=None, positive_peak=None, relative=None, without_peak=None)
    before = fsum(v[1] for v in valid)
    after = fsum(v[2] for v in valid)
    net = fsum(v[3] for v in valid)
    pos = fsum(v[3] for v in valid if v[3] > 0)
    neg = fsum(-v[3] for v in valid if v[3] < 0)
    absolute = fsum(abs(v[3]) for v in valid)
    if not isclose(after-before, net, abs_tol=1e-12, rel_tol=1e-9):
        raise ValueError("Unreconciled window net")
    peak = positive_peak = without = None
    if absolute:
        index, _, _, delta = max(valid, key=lambda v: (abs(v[3]), -v[0]))
        peak = dict(start=index, delta=delta, absolute_share=abs(delta)/absolute,
                    signed_share=delta/net if net else None)
        other = [v for v in valid if v[0] != index]
        if other:
            a, b = (fsum(v[i] for v in other) for i in (1, 2))
            without = dict(before=a, after=b, net=fsum(v[3] for v in other),
                           relative=(b-a)/a if a else None)
    if pos:
        index, _, _, amount = max(valid, key=lambda v: (v[3], -v[0]))
        positive_peak = dict(start=index, delta=amount, share=amount/pos)
    return dict(out, before=before, after=after, net=net, positive=pos, negative=neg,
                absolute=absolute, peak=peak, positive_peak=positive_peak,
                relative=net/before if before else None, without_peak=without)


def order_summary(series):
    """Keep missing, tied and opposite directions; never pool these as independent trials."""
    if set(series) != set(ORDER_KEYS):
        raise ValueError("Incomplete comparison orders")
    values = [series[name] for name in ORDER_KEYS if series[name] is not None]
    if not all(isfinite(v) for v in values):
        raise ValueError("Nonfinite order comparison")
    return dict(
        values=series, valid=len(values), missing=3-len(values),
        increase=sum(v > 0 for v in values), decrease=sum(v < 0 for v in values),
        unchanged=sum(v == 0 for v in values),
        minimum=min(values) if values else None, maximum=max(values) if values else None,
        median=median(values) if values else None,
        positive_all=len(values) == 3 and min(values) > 0,
        negative_all=len(values) == 3 and max(values) < 0,
    )


def validate_windows(traces, windows, last):
    """Use contiguous, matched window spans, never batch numbers from another order."""
    seen = 0
    for w in windows:
        start, end = w["start"], w["end"]
        if start != seen or end < start or end >= last:
            raise ValueError("Gap, overlap or tail included in complete windows")
        section = traces[start:end+1]
        if any(t["window_start"] != start or t["phase"] != w["phase"] for t in section):
            raise ValueError("Wrong order-specific window")
        if sum(sum(t["road"]) for t in section) != w["road"] or sum(
            sum(t["extra"]) for t in section
        ) != w["extra_slots"]:
            raise ValueError("Wrong source population in window")
        for a, b in PAIRS:
            k = pair_name(a, b)
            hits = [t["index"] for t in section if t["different"][k]]
            if hits != w["different"][k]:
                raise ValueError("Misplaced changed view")
        seen = end+1
    if seen != last or len(traces) != last+1 or traces[-1]["phase"] != "tail":
        raise ValueError("Missing or expanded tail")


def local_background(trace, window, pair):
    """For a given pair, include only its changed night slots. Also keep the third arm."""
    changed = trace["different"][pair]
    slots = {a: {v["slot"]: v for v in trace[a]["background_zones"]} for a in ARMS}
    valid = all(window[a]["mixed"]["status"] == "ok" for a in ARMS)
    result = []
    for j in changed:
        if any(j not in slots[a] for a in ARMS):
            raise ValueError("Missing local background slot")
        source = slots[ARMS[0]][j]["source"]
        row = dict(image=trace["items"][j], slot=j, source=source, batch=trace["index"],
                   start=window["start"], phase=window["phase"], common=valid)
        for a in ARMS:
            e = slots[a][j]
            if e["source"] != source:
                raise ValueError("Source mismatch")
            factor = window[a]["mixed"]["factor"] if valid else None
            groups = {}
            for label, values in e["values"].items():
                for zone, data in values.items():
                    groups[label+"."+zone] = dict(count=data["count"], pre=data["l1"],
                                                   post=data["l1"]*factor if valid else None)
            row[a] = groups
        result.append(row)
    return result


def background_sum(records, zone, label=None):
    """Pair the same exposures and use true cell counts, including zero-gradient cells."""
    valid = [t for t in records if t["common"]]
    data = dict(total=len(records), common=len(valid))
    for a in ARMS:
        values = [v for t in valid for k, v in t[a].items()
                  if (k == label+"."+zone if label else k.endswith("."+zone))]
        cells = sum(v["count"] for v in values)
        post = fsum(v["post"] for v in values) if values else None
        data[a] = dict(cells=cells, pre=fsum(v["pre"] for v in values) if values else None,
                       post=post, per_million=post*1e6/cells if cells else None)
    return data


def raw_comparison(old, new, key):
    """Summarize one paired response with true zeros and missing observations kept apart."""
    x, y = old[key], new[key]
    delta = y-x if x is not None and y is not None else None
    return dict(before=x, after=y, delta=delta, relative=delta/x if x and delta is not None else None)


def same_view_signals(records, slots, raw_ids):
    """Track GT trajectories by original identity, retaining the actual batch size at each pass."""
    result = {}
    for r in records:
        k = identity(r)
        if k not in raw_ids:
            continue
        i = k, r["segment"]
        if i in result:
            raise ValueError("Repeated exposure in matched target series")
        slot = slots[r["image"], r["segment"]]
        if (r["batch"], r["slot"]) != (slot["batch"], slot["slot"]):
            raise ValueError("Misplaced target")
        result[i] = dict(
            image=r["image"], raw_id=r["raw_id"], segment=r["segment"], batch=r["batch"],
            slot=r["slot"], size=slot["size"], window=slot["window"],
            **{a: {field: r[a].get(field) for field in (
                "scale", "centers", "stage", "positive", "up", "wins", "losses", "mass",
                "raise_l1", "clip", "post", "denominator", "rounded", "grad_zero",
                "positive_anchors", "up_anchors",
            )} for a in ARMS},
        )
    if Counter(k for k, seg in result) != {k: 4 for k in raw_ids}:
        raise ValueError("Incomplete target series")
    return result
