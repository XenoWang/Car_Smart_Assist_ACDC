"""Independent, identity-based accounting for the fifth geometry arm."""

from collections import defaultdict

from _night_zoom_fallback import STRIDES, compare

REFERENCE = "safe3"
FALLBACK = "to1_25"
GUARD = "guarded"


def identity(row):
    return row["image"], row["raw_id"]


def index_records(rows):
    result = {}
    for r in rows:
        token = identity(r)
        if token in result:
            raise ValueError("Repeated original annotation")
        result[token] = r
    return result


def supported(rows, arm, layer=None):
    def has_center(r):
        counts = r[arm]["effective"]
        if len(counts) != 3 or any(type(v) is not int or v < 0 for v in counts):
            raise ValueError("Invalid effective counts")
        if not r[arm]["loaded"] and any(counts):
            raise ValueError("Filtered label cannot have an effective center")
        return any(counts) if layer is None else counts[layer] > 0

    return {identity(r) for r in rows if has_center(r)}


def expected_veto(rows):
    """Read actual whole and unguarded counts. No inference from area or changed totals."""
    index = index_records(rows)
    eligible = [r for r in rows if r[FALLBACK]["scale"] in (2, 1.5, 1.25)]
    lost = supported(eligible, "whole") - supported(eligible, FALLBACK)
    result = defaultdict(list)
    for key in sorted(lost):
        r = index[key]
        result[r["image"]].append(r["raw_id"])
    return dict(result)


def verify_membership(rows):
    """Compare exact support sets, including cases where a new hit could mask a loss."""
    index_records(rows)
    base, fourth, fifth = (supported(rows, a) for a in (REFERENCE, FALLBACK, GUARD))
    recovered = fourth - base
    lost = base - fourth
    if fifth != base | recovered:
        raise ValueError("Support identity mismatch")
    return dict(
        baseline=len(base),
        before=len(fourth),
        after=len(fifth),
        recovered=sorted(recovered),
        rescued=sorted(lost),
        lost=sorted(base - fifth),
        still_empty=sorted({identity(r) for r in rows} - fifth),
    )


def compare_guard(rows, before):
    index_records(rows)
    old, new = (supported(rows, a) for a in (before, GUARD))
    totals = compare(rows, before, GUARD)
    if len(new - old) != totals["recovered"] or len(old - new) != totals["lost_all"]:
        raise ValueError("Support totals disagree")
    layers = {}
    for j, stride in enumerate(STRIDES):
        a, b = (supported(rows, arm, j) for arm in (before, GUARD))
        values = compare(rows, before, GUARD, layer=j)
        if values["recovered"] != len(b - a) or values["lost_all"] != len(a - b):
            raise ValueError("Per-level totals disagree")
        layers[str(stride)] = dict(**values, gained_ids=sorted(b - a), lost_ids=sorted(a - b))
    return dict(
        effective=totals, geometric=compare(rows, before, GUARD, field="geometric"),
        by_stride=layers, gained_ids=sorted(new - old), lost_ids=sorted(old - new),
        switched_off=sum(r[before]["scale"] > 1 and r[GUARD]["scale"] == 1 for r in rows),
        switched_on=sum(r[GUARD]["scale"] > 1 and r[before]["scale"] == 1 for r in rows),
        newly_loaded=sum(r[GUARD]["loaded"] and not r[before]["loaded"] for r in rows),
        no_longer_loaded=sum(r[before]["loaded"] and not r[GUARD]["loaded"] for r in rows),
    )


def join_measured(originals, measured):
    """Retain all four archived candidates; only the guarded records are freshly measured."""
    old, new = index_records(originals), index_records(measured)
    if old.keys() != new.keys():
        raise ValueError("Changed raw denominator")
    result = []
    for key, r in old.items():
        t = new[key]
        if any(r[k] != t[k] for k in ("source", "category", "raw_area", "canvas")):
            raise ValueError("Changed original label")
        result.append({**r, GUARD: t[GUARD], "veto": t["veto"]})
    return result
