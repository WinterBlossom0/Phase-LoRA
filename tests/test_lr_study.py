"""The learning-rate study: its design, its selection rule and its planned statistics."""
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def modules():
    saved = os.environ.get("PHASE_LORA_RUNS_DIR")
    study = load("run_lr_study")
    analysis = load("lr_study_analysis")
    yield study, analysis
    if saved is None:
        os.environ.pop("PHASE_LORA_RUNS_DIR", None)
    else:
        os.environ["PHASE_LORA_RUNS_DIR"] = saved


EVERY = {"svamp": 10, "arc": 10, "mafand_tsn": 10, "mafand_lug": 10}


def test_design_has_every_run_once_with_the_main_settings(modules):
    study, _ = modules
    from phase_lora.run_config import parse, run_tag
    runs = [vars(parse(argv)) for argv in study.design(EVERY)]
    assert len(runs) == 8 * 6 * 2 * 5 == 480
    assert len({run_tag(s) for s in runs}) == 480
    keys = {(study.method_of(s), s["dataset"], study.swept_lr(s), s["seed"]) for s in runs}
    assert len(keys) == 480
    for s in runs:
        assert s["model"] == "qwen3-1.7b-base" and s["rank"] == s["alpha"] == 64 and s["epochs"] == 5
        assert s["max_tokens"] == 3072 and s["clip"] == 1.0 and s["patience"] == 0 and s["grad_ckpt"] == "on"
        assert s["kind"] in ("additive", "polar", "dora", "stiefel", "delora")
        assert s["lam"] == (5e-3 if s["kind"] == "stiefel" else None), "PoLAR at its authors' landing weight"
        riemannian = study.method_of(s) == "riemannian"
        assert s["precond"] == (1e-6 if riemannian else None), "Riemannian LoRA at its authors' damping"
        assert not riemannian or s["kind"] == "additive"
        loraplus = study.method_of(s) == "loraplus"
        assert s["lr_ratio"] == (8.0 if loraplus else None), "LoRA+ at its authors' ratio for LoRA's start"
        if loraplus:
            # the swept rate is A's rate, as in the LoRA+ paper and code; B trains at 8 x A's rate
            assert s["kind"] == "additive" and s["lr"] == pytest.approx(8 * study.swept_lr(s))
        else:
            assert s["lr"] == study.swept_lr(s)
        dual = study.method_of(s) == "dual"
        # the owner's angle rate, 90 degrees in radians, at every swept rate; the swept rate is the lengths' rate
        assert s["angle_lr"] == (pytest.approx(math.pi / 2) if dual else None)
        assert not dual or s["kind"] == "polar"
    for method in study.METHODS:
        assert sorted({study.swept_lr(s) for s in runs if study.method_of(s) == method}) == study.LEARNING_RATES
    seeds = [s["seed"] for s in runs]
    assert seeds == sorted(seeds), "seed by seed, so a stopped study holds complete seeds"
    assert set(seeds) == {6, 7, 8, 9, 10}, "fresh seeds, none shared with the main experiment"


def test_runs_go_to_the_study_directory():
    """In a fresh process, as the scripts run: importing the study first sends every path to runs/lr_study."""
    import subprocess
    code = ("import sys; sys.path.insert(0, 'scripts'); import run_lr_study as s; from phase_lora import RUNS_DIR; "
            "s.check_runs_dir(); print(RUNS_DIR, s.run_sweep.RUNS_DIR, s.run_sweep.FAILURES.parent, sep=chr(10))")
    env = {key: value for key, value in os.environ.items() if key != "PHASE_LORA_RUNS_DIR"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.splitlines() == [str(ROOT / "runs" / "lr_study")] * 3


def test_check_stops_when_the_package_came_first(modules):
    study, _ = modules
    from phase_lora import RUNS_DIR
    if RUNS_DIR == study.STUDY_DIR:
        pytest.skip("this process imported the study first")
    with pytest.raises(SystemExit):
        study.check_runs_dir()


def table(lora_by_rate, phase_by_rate, seeds=5):
    """Cells with the same score for every seed, one task."""
    out = {}
    for lr, value in lora_by_rate.items():
        out[("additive", "svamp", lr)] = np.full(seeds, value, dtype=float)
    for lr, value in phase_by_rate.items():
        out[("polar", "svamp", lr)] = np.full(seeds, value, dtype=float)
    return out


def test_regret_is_the_mean_distance_below_the_best_rate(modules):
    _, analysis = modules
    assert analysis.regret({1e-3: 70.0, 1e-2: 50.0, 3e-2: 40.0}) == pytest.approx((0 + 20 + 30) / 3)
    assert analysis.regret({1e-3: 70.0}) == 0.0


def test_statistic_is_positive_when_phase_lora_falls_less(modules):
    _, analysis = modules
    cells = table({1e-3: 70, 1e-2: 40}, {1e-3: 70, 1e-2: 65})
    assert analysis.statistic(cells) == pytest.approx(15 - 2.5)
    assert analysis.statistic(table({1e-3: 70, 1e-2: 40}, {1e-3: 70, 1e-2: 40})) == 0.0


def test_permutation_p_is_one_for_equal_methods_and_small_for_a_clear_difference(modules):
    _, analysis = modules
    rng = np.random.default_rng(0)
    equal = table({1e-3: 70, 1e-2: 40}, {1e-3: 70, 1e-2: 40})
    assert analysis.permutation_p(equal, 200, rng) == 1.0
    rates = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    noise = np.random.default_rng(1)
    clear = {}
    for lr, lora_mean, phase_mean in zip(rates, [60, 68, 72, 50, 20, 5], [62, 68, 72, 71, 70, 66]):
        clear[("additive", "svamp", lr)] = lora_mean + noise.normal(0, 1, 5)
        clear[("polar", "svamp", lr)] = phase_mean + noise.normal(0, 1, 5)
    assert analysis.permutation_p(clear, 2000, rng) < 0.01


def test_bootstrap_interval_contains_the_estimate_and_is_reproducible(modules):
    _, analysis = modules
    noise = np.random.default_rng(2)
    cells = {(k, "svamp", lr): m + noise.normal(0, 2, 5)
             for k, means in (("additive", [70, 40]), ("polar", [70, 60])) for lr, m in zip([1e-3, 1e-2], means)}
    first = analysis.bootstrap_ci(cells, 500, np.random.default_rng(0))
    second = analysis.bootstrap_ci(cells, 500, np.random.default_rng(0))
    assert first == second
    assert first[0] <= analysis.statistic(cells) <= first[1]


def test_each_seed_selects_its_own_rate_and_skips_diverged_runs(modules):
    _, analysis = modules
    def record(seed, lr, loss, diverged=False):
        return {"method": "polar", "dataset": "arc", "seed": seed, "lr": lr, "best_eval": loss, "diverged": diverged}
    records = [record(1, 1e-3, 0.30), record(1, 3e-3, 0.25),
               record(2, 1e-3, 0.20), record(2, 3e-3, 0.25),
               record(3, 1e-3, 0.40), record(3, 1e-2, 0.10, diverged=True)]
    picks = analysis.select_per_seed(records)
    assert picks[("polar", "arc", 1)]["lr"] == 3e-3
    assert picks[("polar", "arc", 2)]["lr"] == 1e-3
    assert picks[("polar", "arc", 3)]["lr"] == 1e-3, "a diverged run is never selected"


def test_holm_matches_the_textbook_values(modules):
    _, analysis = modules
    assert analysis.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert analysis.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_untestable_comparisons_stay_out_of_holm(modules):
    _, analysis = modules
    assert math.isnan(analysis.welch([20.0] * 5, [25.0] * 5)[1])
    assert analysis.welch([20.0] * 5, [20.0] * 5)[1] == 1.0
    adjusted = analysis.holm([0.01, math.nan, 0.04])
    assert adjusted[0] == pytest.approx(0.02) and math.isnan(adjusted[1]) and adjusted[2] == pytest.approx(0.04)


def test_a_shifted_curve_shows_up_in_the_below_and_above_parts(modules):
    """Same curve, Phase LoRA one rate higher: D is positive only because of the cliff above the best rate;
    the split shows Phase LoRA worse below its best."""
    _, analysis = modules
    rates = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    lora = dict(zip(rates, [60.0, 68.0, 70.0, 40.0, 0.0, 0.0]))
    phase = dict(zip(rates, [50.0, 60.0, 68.0, 70.0, 40.0, 0.0]))
    t = table(lora, phase)
    parts = [analysis.statistic(t, side) for side in ("all", "below", "above")]
    assert parts[0] == pytest.approx(parts[1] + parts[2])
    assert parts[0] > 0 and parts[1] < 0 and parts[2] > 0
    assert sum(analysis.contributions(t).values()) == pytest.approx(parts[0])


def test_cross_fitted_statistic_matches_the_plain_one_without_noise(modules):
    _, analysis = modules
    t = table({1e-3: 70.0, 1e-2: 20.0}, {1e-3: 69.0, 1e-2: 60.0})
    assert analysis.cross_fitted_statistic(t) == pytest.approx(analysis.statistic(t))


def test_added_methods_use_the_same_statistic_with_their_own_baseline(modules):
    """DoRA and PoLAR are compared with Phase LoRA as LoRA is; the permutation swaps only that pair's runs."""
    _, analysis = modules
    cells = table({1e-3: 70, 1e-2: 40}, {1e-3: 70, 1e-2: 65})
    for lr, value in {1e-3: 70, 1e-2: 60}.items():
        cells[("dora", "svamp", lr)] = np.full(5, value, dtype=float)
    assert analysis.statistic(cells) == pytest.approx(15 - 2.5)
    assert analysis.statistic(cells, baseline="dora") == pytest.approx(5 - 2.5)
    rng = np.random.default_rng(0)
    function = lambda t: analysis.statistic(t, baseline="dora")  # noqa: E731
    p = analysis.permutation_p(cells, 200, rng, function, baseline="dora")
    assert 0 < p <= 1
