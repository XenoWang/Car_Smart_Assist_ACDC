"""Hand-counted, non-image fixtures for second-version allocation constraints."""
from collections import Counter
import hashlib
import json

import pytest

from car_smart_assist.data.night_mix_v2 import _allocate, _anchor, _donor, build_night_mix_v2


def obj(cls, area):
    # 16 x (area / 9) native pixels at 1280 wide has exactly this reference area.
    return {"class_id": cls, "box": [0, 0, 16, area / 9]}


def frame(name, weather, *objects):
    return {"image": name + ".jpg", "clip_id": name, "weather": weather,
            "targets": [obj(c, area) for c, area in objects]}


def cases():
    car, mini, ped = (0, 400), (0, 100), (5, 100)
    # Two distinct clear car-only donors are needed. Rain and snow each need an alternate
    # member of a prefix that was represented by a car-only frame in v1.
    old = [frame("r-1", "rainy", car), frame("r0-1", "rainy"),
           frame("s-1", "snowy", car), frame("s0-1", "snowy"),
           frame("c-1", "clear", mini, ped), frame("d-1", "clear", mini, ped)]
    choices = old + [frame("r-2", "rainy", (0, 36), (5, 36), (1, 400)),
                     frame("s-2", "snowy", mini, ped),
                     frame("p-1", "clear", car), frame("q-1", "clear", car)]
    a = (1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0)
    b = (0, 1, 0, 0, 1, 0) + (0,) * 6
    large = (0, 0, 1) + (0,) * 9
    empty = (0,) * 12
    return [a, b, large, large, empty, empty], choices, old


def test_both_boundary_conventions():
    areas = (63, 64, 255, 256)
    ids = (0, 5)
    outside = frame("size-1", "clear", *((c, a) for c in ids for a in areas))
    local = {"boxes": [[c, .5, .5, 1 / 960, a / 540] for c in ids for a in areas]}
    assert _donor(outside) == _anchor(local) == (1, 2, 1, 1, 2, 1) + (0,) * 6


def test_select_whole_frames_not_the_first_member_of_each_prefix():
    native, choices, old = cases()
    chosen, info = _allocate(native, choices, old)
    assert {r["clip_id"] for r in chosen} == {"r-2", "s-2", "r0-1", "s0-1", "p-1", "q-1"}
    assert info["same_density_count"] == 6
    assert info["wet_v1"] == {"rainy": [0, 0, 0], "snowy": [0, 0, 0]}
    assert info["wet_v2"] == {"rainy": [1, 1, 1], "snowy": [1, 1, 0]}
    assert info["weather_actual"] == {"clear": 2, "rainy": 2, "snowy": 2}
    assert Counter(t["class_id"] for f in chosen for t in f["targets"]) == {0: 4, 1: 1, 5: 2}
    assert _allocate(native, choices[::-1], old) == (chosen, info)


@pytest.mark.parametrize("issue", ["only_one_prefix", "wrong_sub64_person", "wrong_sub64_car",
                                  "truck_missing", "no_wet_pedestrian", "no_diversity"])
def test_never_relax_a_constraint(issue):
    native, choices, old = cases()
    if issue == "only_one_prefix":
        choices[7]["clip_id"] = "r-3"  # Rain and snow cannot both use prefix r.
    elif issue == "wrong_sub64_person":
        choices[6]["targets"][1] = obj(5, 100)
    elif issue == "wrong_sub64_car":
        choices[6]["targets"][0] = obj(0, 64)
    elif issue == "truck_missing":
        choices[6]["targets"].pop()
    elif issue == "no_wet_pedestrian":
        choices[7]["weather"] = "clear"
    else:
        choices = [row for row in choices if row["clip_id"][0] in ("r", "s")]
    with pytest.raises(ValueError, match="Cannot certify|Insufficient distinct"):
        _allocate(native, choices, old)


def test_break_density_ties_with_smallest_wet_person_coverage():
    native, choices, old = cases()
    # One extra medium person frame permits either allocation of the single <64 person.
    native.append((0, 0, 0, 0, 1, 0) + (0,) * 6)
    old = old + [frame("extra-1", "clear", (5, 100))]
    choices += [old[-1], frame("extra-2", "clear", (5, 36)),
                frame("r-3", "rainy", (0, 36), (5, 100), (1, 400))]
    selected, info = _allocate(native, choices, old)
    assert {f["clip_id"] for f in selected} >= {"r-2", "extra-1"}
    assert info["wet_v2"]["rainy"] == [1, 1, 1] and info["same_density_count"] == 7


def test_timeout_cannot_publish_an_incumbent(monkeypatch):
    from types import SimpleNamespace
    from scipy import optimize

    def timeout(*args, **kwargs):
        return SimpleNamespace(success=False, status=1, message="time limit", x=[1])

    monkeypatch.setattr(optimize, "milp", timeout)
    with pytest.raises(ValueError, match="status 1"):
        _allocate(*cases())


@pytest.mark.parametrize("asset", ["receipt", "plan"])
def test_first_plan_must_remain_bound_to_its_receipt(tmp_path, asset):
    plan = tmp_path / "plan.json"
    receipt = tmp_path / "accepted.json"
    plan.write_bytes(b"{}")
    checksum = hashlib.sha256(plan.read_bytes()).hexdigest()
    receipt.write_text(json.dumps({"checksums": {"plan.json": checksum}}), encoding="utf8")
    original = hashlib.sha256(receipt.read_bytes()).hexdigest()
    changed = receipt if asset == "receipt" else plan
    changed.write_bytes(changed.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed input"):
        build_night_mix_v2(tmp_path, tmp_path, tmp_path, receipt, original)


def test_wet_counts_do_not_allow_one_image_to_cover_a_whole_weather_group():
    native, choices, old = cases()
    # v1 already contains a rainy image with a tiny person. One out of two would not increase it.
    old[0] = frame("baseline-1", "rainy", (5, 36))
    with pytest.raises(ValueError, match="wet-weather quota"):
        _allocate(native, choices, old)


@pytest.mark.parametrize("where", ["first", "intake"])
def test_cli_refuses_even_new_files_in_protected_directories(tmp_path, monkeypatch, where):
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("check_v2_entry", root / "scripts/prepare_night_mix_v2.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    reports = tmp_path / "artifacts/reports"
    for name in ("first", "intake"):
        folder = reports / name
        folder.mkdir(parents=True)
        (folder / "accepted.json").write_bytes(b"{}")
    forbidden = reports / where / "fresh.json"
    with pytest.raises(SystemExit) as caught:
        cli.main(["--baseline", str(reports / "first/accepted.json"), "--baseline-sha256", "0"*64,
                  "--intake", str(reports / "intake/accepted.json"), "--output", str(forbidden)])
    assert caught.value.code == 2 and not forbidden.exists()
