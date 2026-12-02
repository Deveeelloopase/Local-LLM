"""Hybrid GPU/CPU split, calibration search and workload-based KV selection."""
import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest

from local_llm_core.engine.autoconfig import calibrate, planner
from local_llm_core.engine.autoconfig.machine import MachineFacts
from local_llm_core.engine.autoconfig.store import BenchStore

N_LAYER = 24


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    pytest.importorskip("gguf")
    out = tmp_path_factory.mktemp("m") / "layers.gguf"
    maker = Path(__file__).with_name("make_tiny_model.py")
    subprocess.run([sys.executable, str(maker), str(out), str(N_LAYER)],
                   check=True, capture_output=True)
    return str(out)


def machine(**kw):
    base = dict(cpu_model="test cpu", physical_cores=4, logical_threads=8,
                ram_total_mb=16000, ram_available_mb=12000, ram_channels=2,
                ram_bandwidth_gbps=20.0, gpu_name="vega", gpu_vendor="amd", gpu_count=1,
                backend="vulkan", uma=True, vram_carveout_mb=2048, gtt_mb=8000,
                device_budget_mb=8000, memlock_mb=-1, llama_cpp_version="0.3.36")
    base.update(kw)
    return MachineFacts(**base)


def settings(device, **kw):
    return dataclasses.replace(planner.PlannerSettings(device=device), **kw)


def plan_one(model, s, m=None, bench=None, **profile):
    src = {"path": model, "autoload": True, **profile}
    plan = planner.Planner(m or machine(), s, bench).plan([src])
    return next(iter(plan.models.values()))


def layers(mp):
    return int(mp.fields["num_gpu_layers"])


def test_hybrid_really_splits(model):
    assert layers(plan_one(model, settings("hybrid"))) == N_LAYER // 2


def test_hybrid_fraction_and_operator_layers(model):
    assert layers(plan_one(model, settings("hybrid", hybrid_gpu_fraction=0.25))) == 6
    assert layers(plan_one(model, settings("hybrid", gpu_layers=9))) == 9
    # even an oversized request stays a split
    assert layers(plan_one(model, settings("hybrid", gpu_layers=999))) == N_LAYER - 1


def test_other_policies_unchanged(model):
    assert layers(plan_one(model, settings("gpu"))) == N_LAYER
    assert layers(plan_one(model, settings("auto"))) == N_LAYER
    assert layers(plan_one(model, settings("cpu"))) == 0


def test_profile_device_overrides_global(model):
    assert layers(plan_one(model, settings("auto"), device="hybrid")) == N_LAYER // 2
    assert layers(plan_one(model, settings("hybrid"), device="gpu")) == N_LAYER
    assert layers(plan_one(model, settings("hybrid"), num_gpu_layers=3)) == 3


def test_hybrid_without_gpu_runs_on_cpu(model):
    mp = plan_one(model, settings("hybrid"), machine(gpu_name="", backend="cpu", uma=False,
                                                     device_budget_mb=0, gpu_count=0))
    assert layers(mp) == 0


def fake_runner(best_split, best_threads=3, fail_above=None):
    calls = []

    def run(spec, _timeout):
        calls.append(dict(spec))
        ngl, threads = spec["ngl"], spec["threads"]
        if fail_above is not None and ngl > fail_above:
            return {"ok": False, "error": "out of memory"}
        decode = 10.0 - abs(ngl - best_split) * 0.3 - abs(threads - best_threads) * 1.0
        prefill = {"f16": 15.0, "q8_0": 36.0}.get(spec["kv"], 30.0)
        return {"ok": True, "decode_tps": max(0.5, decode), "prefill_tps": prefill,
                "backend": "vulkan", "offloaded": str(ngl)}

    run.calls = calls
    return run


def calibrator(tmp_path, s, runner, m=None):
    store = BenchStore(tmp_path / "bench.json")
    return calibrate.Calibrator(m or machine(), store, s, runner=runner,
                                kv_types=["f16", "q8_0"]), store


def test_calibration_finds_best_split_and_threads(model, tmp_path):
    s = settings("hybrid")
    runner = fake_runner(best_split=15)
    cal, store = calibrator(tmp_path, s, runner)
    mp = plan_one(model, s)
    assert cal.needs_calibration(mp)
    assert cal.calibrate_model(mp).status == "measured"
    rec = store.get(mp.facts.file_name)
    assert abs(rec["hybrid_gpu_layers"] - 15) <= 1
    assert rec["verified_gpu_layers"] is None          # a split is not a ceiling
    assert rec["threads"] == 3
    assert not cal.needs_calibration(mp)
    replanned = plan_one(model, s, bench=store.records())
    assert layers(replanned) == rec["hybrid_gpu_layers"]
    assert replanned.fields["n_threads"] == 3
    # leaving hybrid must not inherit the split as a limit
    assert layers(plan_one(model, settings("auto"), bench=store.records())) == N_LAYER


def test_policy_change_triggers_recalibration(model, tmp_path):
    cal, store = calibrator(tmp_path, settings("auto"), fake_runner(best_split=24))
    mp = plan_one(model, settings("auto"))
    cal.calibrate_model(mp)
    hybrid = calibrate.Calibrator(machine(), store, settings("hybrid"),
                                  runner=fake_runner(best_split=12))
    assert hybrid.needs_calibration(plan_one(model, settings("hybrid")))


def test_load_failure_is_still_a_cap(model, tmp_path):
    s = settings("gpu")
    cal, store = calibrator(tmp_path, s, fake_runner(best_split=24, fail_above=20))
    mp = plan_one(model, s)
    cal.calibrate_model(mp)
    cap = store.get(mp.facts.file_name)["verified_gpu_layers"]
    assert cap is not None and cap <= 20
    assert layers(plan_one(model, settings("auto"), bench=store.records())) == cap


def test_pick_best_weighs_prefill():
    rows = [{"kv": "f16", "decode_tps": 2.81, "prefill_tps": 15.7},
            {"kv": "q8_0", "decode_tps": 2.89, "prefill_tps": 36.6}]
    assert calibrate.Calibrator.pick_best(rows)["kv"] == "q8_0"
    equal = [dict(rows[0], prefill_tps=36.6, decode_tps=2.89), rows[1]]
    assert calibrate.Calibrator.pick_best(equal)["kv"] == "f16"
    assert planner._workload_kv({"variants": rows, "kv_cache_quant": "f16"},
                                planner.PlannerSettings()) == "q8_0"
