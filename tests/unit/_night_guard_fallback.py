"""Independent geometric references and paired accounting for center-preserving retries."""

from collections import Counter, defaultdict

from _night_center_guard import FALLBACK, GUARD, identity, index_records, supported
from _night_zoom_fallback import ALL, STRIDES, centers, compare, oracle, stored_box

SIXTH = "stepped"
REFERENCES = (*ALL, GUARD)
VIEWS = (*REFERENCES, SIXTH)


def check_search(raw, original, result):
    """Enumerate feasible integer origins, then test strict interiors on the actual FP32 grid.

    'original' is the sealed whole-image label list, in raw order. Use independent
    scalar storage arithmetic, not the selector's vectorized box or axis helpers.
    """
    if len(original) != len(raw) or any(
        q["raw_id"] != ref["raw_id"] or q["loaded_id"] != ref["loaded_id"]
        for q, ref in zip(raw, original, strict=True)
    ):
        raise ValueError("Changed original identity or loader order")
    protected = set()
    for q in original:
        if centers(q["decoded"]) != q["effective"]:
            raise ValueError("Inconsistent whole-image reference")
        if any(q["effective"]):
            protected.add(q["raw_id"])
    options = oracle(raw)
    trigger = any(q["category"] in (0, 5) and q["raw_area"] < 64 for q in raw)
    order = (3.0, 2.0, 1.5, 1.25) if trigger else (3.0,)
    expected = (1.0, 0, 0)
    trace = []
    for scale in order:
        if len(trace) == len(result.attempts):
            raise ValueError("Stopped before the next lower scale")
        step = result.attempts[len(trace)]
        if step.scale != scale:
            raise ValueError("Invalid retry order")
        offset = options[scale]
        if offset is None:
            if step.candidate is not None or step.lost_ids or step.reason in ("zoom", "lost_centers"):
                raise ValueError("Unsafe geometric candidate")
            if (step.reason == "no_tiny") != (not trigger):
                raise ValueError("Incorrect trigger")
            trace.append(dict(scale=scale, reason=step.reason, offset=None, lost_ids=[]))
            continue
        candidate = step.candidate
        if candidate is None or (candidate.scale, candidate.left, candidate.top) != (scale, *offset):
            raise ValueError("Skipped or shifted a feasible crop")
        lost = []
        if scale != 3:
            dx, dy = offset
            for q in raw:
                if q["raw_id"] not in protected:
                    continue
                x, y, r, b = q["canvas"]
                decoded = stored_box((
                    scale*x-dx, scale*(y-252)-dy+252, scale*r-dx, scale*(b-252)-dy+252
                ))
                if not any(centers(decoded)):
                    lost.append(q["raw_id"])
        reason = "lost_centers" if lost else "zoom"
        if tuple(sorted(lost)) != step.lost_ids or step.reason != reason:
            raise ValueError("Wrong center veto or original label IDs")
        trace.append(dict(scale=scale, reason=reason, offset=list(offset), lost_ids=sorted(lost)))
        if not lost:
            expected = (scale, *offset)
            break
    view = result.view
    if len(result.attempts) != len(trace) or (view.scale, view.left, view.top) != expected:
        raise ValueError("Did not take the first admissible view")
    return trace


def profile(rows, arm):
    """Count labels, not matches. A one-center box appears on exactly one layer."""
    index_records(rows)
    live = supported(rows, arm)
    values = [r[arm] for r in rows]
    count = dict(
        total=len(rows), zoomed=sum(v["scale"] > 1 for v in values),
        filtered=sum(not v["loaded"] for v in values),
        no_center=sum(v["loaded"] and not any(v["effective"]) for v in values),
        supported=len(live), geometric_supported=sum(any(v["geometric"]) for v in values),
        points=sum(sum(v["effective"]) for v in values),
        float_changed=sum(v["loaded"] and v["geometric"] != v["effective"] for v in values),
        by_stride={str(s): dict(points=sum(v["effective"][j] for v in values),
                                supported=len(supported(rows, arm, j)))
                   for j, s in enumerate(STRIDES)},
    )
    if count["filtered"] + count["no_center"] + count["supported"] != count["total"]:
        raise ValueError("Incorrect support denominator")
    return count


def layers(v):
    return tuple(s for s, n in zip(STRIDES, v["effective"], strict=True) if n)


def compare_views(rows, old, new=SIXTH):
    """Reconcile count changes with actual identities, including partial layer loss."""
    index_records(rows)
    pa, pb = supported(rows, old), supported(rows, new)
    effective = compare(rows, old, new)
    if effective["recovered"] != len(pb - pa) or effective["lost_all"] != len(pa - pb):
        raise ValueError("Changed support identity")
    by_stride = {}
    for i, stride in enumerate(STRIDES):
        a, b = supported(rows, old, i), supported(rows, new, i)
        t = compare(rows, old, new, layer=i)
        if (t["recovered"], t["lost_all"]) != (len(b - a), len(a - b)):
            raise ValueError("Incorrect per-layer gains or losses")
        by_stride[str(stride)] = dict(**t, gained_ids=sorted(b-a), lost_ids=sorted(a-b))
    if sum(t["net_points"] for t in by_stride.values()) != effective["net_points"]:
        raise ValueError("Unreconciled point changes")
    singles = [set(), set()]
    moves = Counter()
    changed_layers = []
    for row in rows:
        key = identity(row)
        before, after = (row[a] for a in (old, new))
        for ids, v in zip(singles, (before, after), strict=True):
            if sum(v["effective"]) == 1:
                ids.add(key)
        prior, now = layers(before), layers(after)
        moves[prior, now] += 1
        if prior != now and prior and now:
            changed_layers.append(key)
    one, two = singles
    return dict(
        effective=effective, geometric=compare(rows, old, new, field="geometric"),
        gained_ids=sorted(pb-pa), lost_ids=sorted(pa-pb), by_stride=by_stride,
        migration=[dict(before=l, after=r, boxes=n) for (l, r), n in sorted(moves.items())],
        retained_changed_layers=sorted(changed_layers),
        singles=dict(before=len(one), after=len(two), kept=sorted(one & two),
                     zero_to_one=sorted(two-pa), many_to_one=sorted((two & pa)-one),
                     one_to_many=sorted((one & pb)-two), one_to_zero=sorted(one-pb)),
    )


def neighbor_recovery(rows):
    """A gain on one label cannot compensate for another label's remaining deficit."""
    index_records(rows)
    result = []
    counts = Counter()
    for row in rows:
        before, whole, after = [row[a]["effective"] for a in (FALLBACK, GUARD, SIXTH)]
        goal, start, actual = map(sum, (before, whole, after))
        if not goal > start > 0:
            raise ValueError("Expected an original fourth-to-fifth point reduction")
        gap = goal-start
        delta = actual-start
        regained = min(gap, max(delta, 0))
        status = ("further_loss" if delta < 0 else "same" if delta == 0
                  else "partial" if delta < gap else "full" if delta == gap else "above")
        counts[status] += 1
        result.append(dict(
            image=row["image"], raw_id=row["raw_id"], category=row["category"], source=row["source"],
            fourth=before, fifth=whole, sixth=after,
            by_stride_change=[b-a for a, b in zip(whole, after, strict=True)],
            status=status, gap=gap, regained=regained, remaining=max(goal-actual, 0),
            further_loss=max(-delta, 0), above=max(actual-goal, 0),
        ))
    total = {k: sum(t[k] for t in result) for k in
             ("gap", "regained", "remaining", "further_loss", "above")}
    if total["gap"]-total["regained"]+total["further_loss"] != total["remaining"]:
        raise ValueError("Inconsistent recovery totals")
    return dict(**total, counts=dict(counts), rows=result,
                fraction=total["regained"]/total["gap"] if total["gap"] else None)


def single_centers(rows, arm):
    """List unique centers and all other loaded labels containing the same physical point."""
    index_records(rows)
    images = defaultdict(list)
    for row in rows:
        images[row["image"]].append(row)
    result = []
    for row in rows:
        label = row[arm]
        if sum(label["effective"]) != 1:
            continue
        if not label["loaded"] or centers(label["decoded"]) != label["effective"]:
            raise ValueError("Invalid single-center record")
        stride, = layers(label)
        axis = range(stride//2, 1152, stride)
        l, t, r, b = label["decoded"]
        x, = [u for u in axis if min(u-l, r-u) > 1e-9]
        y, = [v for v in axis if min(v-t, b-v) > 1e-9]
        others = []
        for other in images[row["image"]]:
            if other["raw_id"] == row["raw_id"] or not other[arm]["loaded"]:
                continue
            left, top, right, bottom = other[arm]["decoded"]
            if min(x-left, y-top, right-x, bottom-y) > 1e-9:
                others.append(other["raw_id"])
        result.append(dict(image=row["image"], raw_id=row["raw_id"], source=row["source"],
                           category=row["category"], stride=stride, xy=[x, y], shared=sorted(others)))
    return result


def retained_members(rows, recovered, rescued):
    """Report lost identities even if other recovered labels keep totals unchanged."""
    table = index_records(rows)
    if not recovered.isdisjoint(rescued) or not (recovered | rescued) <= table.keys():
        raise ValueError("Invalid historical membership")
    current = supported(rows, SIXTH)
    previous = supported(rows, GUARD)
    if not (recovered | rescued) <= previous:
        raise ValueError("Inconsistent fifth-arm support")
    return dict(
        total=len(rows), supported=len(current), gained=sorted(current-previous),
        lost=sorted(previous-current), empty=sorted(table.keys()-current),
        preserved_recoveries=sorted(recovered & current), missing_recoveries=sorted(recovered-current),
        preserved_rescues=sorted(rescued & current), missing_rescues=sorted(rescued-current),
        losses={a: sorted(supported(rows, a)-current) for a in REFERENCES},
    )
