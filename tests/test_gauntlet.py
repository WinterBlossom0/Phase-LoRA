"""The tuning study: the new training options, the search design, and Optuna's replay."""
import glob
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from phase_lora.run_config import parse, run_tag            # noqa: E402
from phase_lora.train_utils import make_optimizer           # noqa: E402

EVERY = {"svamp": 10, "arc": 10}


@pytest.fixture(scope="module")
def gauntlet():
    saved = os.environ.get("PHASE_LORA_RUNS_DIR")
    spec = importlib.util.spec_from_file_location("run_gauntlet", ROOT / "scripts" / "run_gauntlet.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    if saved is None:
        os.environ.pop("PHASE_LORA_RUNS_DIR", None)
    else:
        os.environ["PHASE_LORA_RUNS_DIR"] = saved


# ---- the new options leave the main experiment untouched ----

def test_stored_runs_keep_their_file_names():
    """The options added for the study are left out of the hash while unset."""
    paths = sorted(glob.glob(str(ROOT / "runs" / "*.json")))
    checked = 0
    for path in paths:
        result = json.loads(Path(path).read_text())
        if "tag" not in result:
            continue
        settings = {**result["args"], "decay": None, "lr_ratio": None, "precond": None, "prune_epoch": None,
                    "angle_lr": None, "delora_lambda": None, "lambda_lr": None}
        assert run_tag(settings) == result["tag"]
        checked += 1
    if not checked:
        pytest.skip("no stored runs in this checkout")


def test_lr_ratio_needs_lora():
    base = ["--model", "m", "--rank", "8", "--alpha", "8", "--lr", "1e-3", "--train", "1", "--eval", "1",
            "--epochs", "1", "--eval-every", "1", "--max-tokens", "64", "--grad-ckpt", "off", "--seed", "1",
            "--dataset", "svamp", "--clip", "1", "--patience", "0"]
    assert parse(base + ["--kind", "additive", "--lr-ratio", "16"]).lr_ratio == 16
    with pytest.raises(SystemExit):
        parse(base + ["--kind", "polar", "--lr-ratio", "16"])


def test_angle_lr_needs_phase_lora():
    base = ["--model", "m", "--rank", "8", "--alpha", "8", "--lr", "1e-3", "--train", "1", "--eval", "1",
            "--epochs", "1", "--eval-every", "1", "--max-tokens", "64", "--grad-ckpt", "off", "--seed", "1",
            "--dataset", "svamp", "--clip", "1", "--patience", "0"]
    assert parse(base + ["--kind", "polar", "--angle-lr", "1e-2"]).angle_lr == 1e-2
    for kind in ("additive", "dora", "phase_dora", "stiefel", "phase_stiefel"):
        with pytest.raises(SystemExit):
            parse(base + ["--kind", kind, "--angle-lr", "1e-2", "--lam", "0.1"])


def params_pair():
    torch.manual_seed(0)
    return [torch.nn.Parameter(torch.randn(3, 3)), torch.nn.Parameter(torch.randn(3, 3))]


def test_unset_options_give_the_main_experiments_adam():
    opt = make_optimizer(params_pair(), 1e-3, 1.0)
    assert type(opt) is torch.optim.Adam and opt.defaults["weight_decay"] == 0.0
    assert len(opt.param_groups) == 1


def test_decay_shrinks_only_the_chosen_parameters_by_exp_minus_d_over_the_run():
    """Zero gradients: Adam's step is 0, so only decay moves the parameters. Over a cosine run of T steps the
    decayed parameter keeps prod(1 - lr_t * wd) ~ exp(-D), whatever the base learning rate."""
    import math
    from phase_lora.train_utils import cosine_sum
    steps, total = 70, 0.5
    for lr in (1e-4, 3e-3):
        shrunk, kept = params_pair()
        start = shrunk.detach().clone(), kept.detach().clone()
        opt = make_optimizer([shrunk, kept], lr, 1.0, decay=total, decay_params=[shrunk],
                             schedule_sum=cosine_sum(steps))
        assert type(opt) is torch.optim.AdamW
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            for q in (shrunk, kept):
                q.grad = torch.zeros_like(q)
            opt.step()
            sched.step()
        ratio = (shrunk.detach() / start[0]).mean().item()
        assert ratio == pytest.approx(math.exp(-total), rel=0.02)
        assert torch.equal(kept.detach(), start[1])
    with pytest.raises(ValueError):
        make_optimizer(params_pair(), 1e-3, 1.0, decay=0.5, decay_params=[], schedule_sum=10.0)


def test_decayed_names_match_the_plan():
    from phase_lora.train_utils import decayed
    assert decayed("base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight")
    assert decayed("base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight")
    assert not decayed("base_model.model.layers.0.self_attn.q_proj.lora_magnitude_vector.default.weight")
    assert decayed("model.layers.0.self_attn.q_proj.rho_a") and decayed("model.layers.0.self_attn.v_proj.rho_b")
    assert not decayed("model.layers.0.self_attn.q_proj.phi_a") and not decayed("model.layers.0.self_attn.q_proj.magnitude")
    assert decayed("model.layers.0.self_attn.q_proj.theta")
    assert not any(decayed(f"model.layers.0.self_attn.q_proj.{n}") for n in ("X", "Y", "rho_x", "rho_y", "phi_x", "phi_y"))


def test_lora_plus_lr_is_bs_rate_and_a_trains_slower():
    slow, fast = params_pair()
    opt = make_optimizer([slow, fast], 1e-3, 1.0, fast=[fast], lr_ratio=16.0)
    lrs = {id(q): group["lr"] for group in opt.param_groups for q in group["params"]}
    assert lrs[id(fast)] == pytest.approx(1e-3) and lrs[id(slow)] == pytest.approx(1e-3 / 16)
    with pytest.raises(ValueError):
        make_optimizer([slow], 1e-3, 1.0, fast=[fast], lr_ratio=16.0)


def test_phase_lora_dual_angles_and_lengths_have_their_own_rates():
    """Angles at angle_lr, lengths at lr; decay on the lengths only, its weight decay set by the length rate."""
    lengths, angles = params_pair()
    opt = make_optimizer([lengths, angles], 1e-3, 1.0, angles=[angles], angle_lr=5e-2)
    groups = {id(q): group for group in opt.param_groups for q in group["params"]}
    assert type(opt) is torch.optim.Adam
    assert groups[id(lengths)]["lr"] == 1e-3 and groups[id(angles)]["lr"] == 5e-2
    opt = make_optimizer([lengths, angles], 1e-3, 1.0, decay=0.5, decay_params=[lengths], schedule_sum=10.0,
                         angles=[angles], angle_lr=5e-2)
    groups = {id(q): group for group in opt.param_groups for q in group["params"]}
    assert groups[id(lengths)]["weight_decay"] == pytest.approx(0.5 / (1e-3 * 10.0))
    assert groups[id(angles)]["weight_decay"] == 0.0 and groups[id(angles)]["lr"] == 5e-2
    with pytest.raises(ValueError):
        make_optimizer([lengths], 1e-3, 1.0, angles=[angles], angle_lr=5e-2)          # angles not trained
    with pytest.raises(ValueError):
        make_optimizer([lengths, angles], 1e-3, 1.0, angles=[angles], angle_lr=5e-2, fast=[angles], lr_ratio=2.0)


# ---- the design ----

def test_every_method_searches_the_same_range_for_a_shared_knob(gauntlet):
    shapes = {}
    for method in gauntlet.METHODS:
        for knob, dist in gauntlet.distributions(method).items():
            assert dist.log
            shapes.setdefault(knob, set()).add((dist.low, dist.high))
    assert all(len(ranges) == 1 for ranges in shapes.values())
    assert gauntlet.knobs("LoRA") == ["lr", "alpha", "decay"]
    assert gauntlet.knobs("PoLAR") == ["lr", "alpha", "decay", "lam"]
    assert gauntlet.knobs("LoRA+") == ["lr", "alpha", "decay", "lr_ratio"]
    assert gauntlet.knobs("Riemannian LoRA") == ["lr", "alpha", "decay", "precond"]
    assert gauntlet.knobs("Phase LoRA Dual") == ["lr", "alpha", "decay", "angle_lr"]
    assert gauntlet.knobs("DeLoRA") == ["lr", "delora_lambda", "decay", "lambda_lr"]
    assert gauntlet.SPACE["delora_lambda"] == gauntlet.SPACE["alpha"], "DeLoRA's bound searches alpha's range"
    assert gauntlet.SPACE["lambda_lr"] == gauntlet.SPACE["lr"]
    assert len(gauntlet.METHODS) == 8


def test_seeds_are_new(gauntlet):
    used = set(range(1, 11))                     # main experiment and learning-rate study
    assert gauntlet.TUNE_SEED not in used and not used & set(gauntlet.FINAL_SEEDS)
    assert gauntlet.TUNE_SEED not in gauntlet.FINAL_SEEDS and len(gauntlet.FINAL_SEEDS) == 5


def test_tries_and_final_runs_parse_with_the_main_settings(gauntlet):
    tags = set()
    for method in gauntlet.METHODS:
        params = {"lr": 1e-3, "alpha": 64.0, "decay": 0.01, "lam": 0.1, "lr_ratio": 16.0, "precond": 1e-3,
                  "angle_lr": 1e-2, "delora_lambda": 15.0, "lambda_lr": 5e-3}
        params = {knob: params[knob] for knob in gauntlet.knobs(method)}
        for prune in (True, False):
            s = vars(parse(gauntlet.argv_for("svamp", method, params, 11, EVERY, prune)))
            assert s["kind"] == gauntlet.METHODS[method] and s["model"] == "qwen3-1.7b-base"
            assert s["rank"] == 64 and s["epochs"] == 5 and s["max_tokens"] == 3072 and s["clip"] == 1.0
            assert s["patience"] == 0 and s["alpha"] == 64.0
            assert s["decay"] == 0.01
            assert s["prune_epoch"] == (1 if prune else None)
            assert (s["lr_ratio"] == 16.0) == (method == "LoRA+")
            assert (s["precond"] == 1e-3) == (method == "Riemannian LoRA")
            assert (s["angle_lr"] == 1e-2) == (method == "Phase LoRA Dual")
            assert (s["delora_lambda"] == 15.0) == (s["lambda_lr"] == 5e-3) == (method == "DeLoRA")
            assert gauntlet.method_of(s) == method
            tags.add(run_tag(s))
    assert len(tags) == 2 * len(gauntlet.METHODS), "methods that share a kind must never share a file"


def test_argv_round_trips_floats_exactly(gauntlet):
    params = {"lr": 0.00012345678901234567, "alpha": 13.371337, "decay": 3.3e-5}
    s = vars(parse(gauntlet.argv_for("arc", "LoRA", params, 11, EVERY, True)))
    assert (s["lr"], s["alpha"], s["decay"]) == (params["lr"], params["alpha"], params["decay"])


def test_objective_counts_a_diverged_try_as_the_untrained_loss(gauntlet):
    assert gauntlet.objective({"hist": [[0, 1.7], [5, 0.3]], "diverged_at": None, "best_eval": 0.3}) == 0.3
    assert gauntlet.objective({"hist": [[0, 1.7], [5, 0.3]], "diverged_at": 9, "best_eval": 0.3}) == 1.7


def test_best_try_breaks_ties_by_the_earlier_try(gauntlet):
    tries = [{"try": 1, "value": 0.5}, {"try": 2, "value": 0.2}, {"try": 3, "value": 0.2}]
    assert gauntlet.best_try(tries)["try"] == 2


# ---- Optuna: replay and common random numbers ----

def fake_loss(params):
    """A smooth stand-in for the dev loss: best near lr 1e-3, alpha (or DeLoRA's bound in its place) 64."""
    import math
    scale = params["alpha"] if "alpha" in params else params["delora_lambda"]
    return (math.log10(params["lr"]) + 3) ** 2 + 0.1 * (math.log2(scale) - 6) ** 2


def asked(gauntlet, method, trials):
    study = gauntlet.new_study(method)
    seen = []
    for _ in range(trials):
        trial = study.ask(gauntlet.distributions(method))
        seen.append(trial.params)
        study.tell(trial, fake_loss(trial.params))
    return seen


def test_a_study_replays_to_the_same_tries(gauntlet):
    """Resuming rebuilds each study from the stored results: the sampler must ask for the same settings."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    assert asked(gauntlet, "PoLAR", 25) == asked(gauntlet, "PoLAR", 25)


def test_every_method_starts_from_the_same_random_tries(gauntlet):
    """All methods share their 10 random starting values of lr, alpha and D; the extra knobs are inside their
    ranges; after the starts, the sampler takes over (TPE asks for something new)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    shared = ("lr", "alpha", "decay")
    tries = {method: asked(gauntlet, method, 11) for method in gauntlet.METHODS}
    first = [{k: p[k] for k in shared} for p in tries["LoRA"][:10]]
    assert len({p["lr"] for p in first}) == 10
    for method, seen in tries.items():
        common = [k for k in shared if k in gauntlet.knobs(method)]
        assert [{k: p[k] for k in common} for p in seen[:10]] == [{k: p[k] for k in common} for p in first], method
        for params in seen:
            assert all(gauntlet.SPACE[k][0] <= v <= gauntlet.SPACE[k][1] for k, v in params.items())
        assert {k: seen[10][k] for k in common} not in [{k: p[k] for k in common} for p in first]
    assert all("decay" in seen[0] for seen in tries.values())
    # DeLoRA's bound sits in alpha's place and takes alpha's starts
    assert [p["delora_lambda"] for p in tries["DeLoRA"][:10]] == [p["alpha"] for p in tries["LoRA"][:10]]


def test_the_number_of_tries_is_fixed_once(gauntlet, tmp_path, monkeypatch):
    """The first final phase of a dataset stores its number of complete rounds; later calls use it and cannot pick
    another, fixing a second dataset later leaves the first one's record alone, fewer than 25 tries need the time
    limit flag, fixed tries must replay as stored, and a method added later must reach the fixed number."""
    records = {("svamp", "LoRA"): [{"try": n, "value": 1.0 / n} for n in (1, 2, 3)],
               ("arc", "LoRA"): [{"try": 1, "value": 1.0}]}
    monkeypatch.setattr(gauntlet, "STUDY_FILE", tmp_path / "tuning.json")
    monkeypatch.setattr(gauntlet, "METHODS", {"LoRA": "additive"})
    monkeypatch.setattr(gauntlet, "tune", lambda every, trials, datasets, methods, *a, **k:
                        {key: [dict(r) for r in v] for key, v in records.items()
                         if key[0] in datasets and key[1] in methods})
    svamp = ["svamp"]
    with pytest.raises(SystemExit):
        gauntlet.fixed_tries(EVERY, svamp)                        # nothing fixed yet: only the final phase fixes
    with pytest.raises(SystemExit, match="of 25 rounds"):
        gauntlet.fixed_tries(EVERY, svamp, fix=True)              # 3 < 25 rounds: tuning is not finished
    assert gauntlet.rounds(gauntlet.fixed_tries(EVERY, svamp, fix=True, dry_run=True, time_limit=True)) == 3
    assert not (tmp_path / "tuning.json").exists()               # a dry run fixes nothing
    assert gauntlet.rounds(gauntlet.fixed_tries(EVERY, svamp, fix=True, time_limit=True)) == 3
    stored = json.loads((tmp_path / "tuning.json").read_text())
    assert stored["rounds"] == {"svamp": 3} and list(stored["studies"]) == ["svamp|LoRA"]
    with pytest.raises(SystemExit):
        gauntlet.fixed_tries(EVERY)                               # ARC is not fixed yet
    records[("svamp", "LoRA")].append({"try": 4, "value": 0.1})  # more tries later do not change the number
    records[("arc", "LoRA")] += [{"try": 2, "value": 0.5}]
    both = gauntlet.fixed_tries(EVERY, fix=True, time_limit=True)  # ARC fixed now, at its own complete rounds
    assert [len(both[("svamp", "LoRA")]), len(both[("arc", "LoRA")])] == [3, 2]
    stored = json.loads((tmp_path / "tuning.json").read_text())
    assert stored["rounds"] == {"svamp": 3, "arc": 2}
    assert len(stored["studies"]["svamp|LoRA"]["tries"]) == 3   # SVAMP's record is not rewritten
    records[("svamp", "LoRA")][1]["value"] = 0.7                  # a fixed try came back different: refuse
    with pytest.raises(SystemExit, match="differ"):
        gauntlet.fixed_tries(EVERY)
    records[("svamp", "LoRA")][1]["value"] = 0.5
    monkeypatch.setitem(gauntlet.METHODS, "Phase LoRA Dual", "polar")    # a method added after both were fixed
    records[("svamp", "Phase LoRA Dual")] = [{"try": n, "value": 1.0} for n in (1, 2)]
    records[("arc", "Phase LoRA Dual")] = []
    with pytest.raises(SystemExit, match="run --phase final first"):
        gauntlet.fixed_tries(EVERY, svamp)                        # its tries are stored only by a final phase
    with pytest.raises(SystemExit, match="only 2 of the 3"):
        gauntlet.fixed_tries(EVERY, svamp, fix=True)              # it must reach the fixed number of tries
    records[("svamp", "Phase LoRA Dual")].append({"try": 3, "value": 0.9})
    records[("svamp", "Phase LoRA Dual")].append({"try": 4, "value": 0.1})
    added = gauntlet.fixed_tries(EVERY, svamp, fix=True)
    assert len(added[("svamp", "Phase LoRA Dual")]) == 3 and len(added[("svamp", "LoRA")]) == 3
    stored = json.loads((tmp_path / "tuning.json").read_text())
    assert stored["rounds"] == {"svamp": 3, "arc": 2} and len(stored["studies"]["svamp|Phase LoRA Dual"]["tries"]) == 3
    assert gauntlet.fixed_tries(EVERY, svamp) == added            # replays as stored now
    records[("svamp", "LoRA")][1:] = []                           # fewer tries than fixed: refuse
    with pytest.raises(SystemExit):
        gauntlet.fixed_tries(EVERY, svamp)


def test_runs_go_to_the_gauntlet_directory():
    code = ("import sys; sys.path.insert(0, 'scripts'); import run_gauntlet as g; from phase_lora import RUNS_DIR; "
            "g.check_runs_dir(); print(RUNS_DIR, g.run_sweep.RUNS_DIR, sep=chr(10))")
    env = {key: value for key, value in os.environ.items() if key != "PHASE_LORA_RUNS_DIR"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.splitlines() == [str(ROOT / "runs" / "gauntlet" / "study")] * 2


@pytest.fixture(scope="module")
def analysis(gauntlet):
    spec = importlib.util.spec_from_file_location("gauntlet_analysis", ROOT / "scripts" / "gauntlet_analysis.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_family_holm_and_welch(analysis):
    import math
    scores = {("svamp", "LoRA"): [70.0, 71.0, 72.0, 70.5, 71.5], ("svamp", "Phase LoRA"): [73.0, 74.0, 75.0, 73.5, 74.5],
              ("svamp", "DoRA"): [70.0] * 5, ("svamp", "PoLAR"): [72.0] * 5}
    rows = analysis.family(scores, [("svamp", "LoRA", "Phase LoRA"), ("svamp", "DoRA", "PoLAR")])
    assert rows[0]["difference"] == pytest.approx(3.0) and rows[0]["p"] < 0.01
    assert rows[0]["ci95"][0] > 0
    assert math.isnan(rows[1]["p"]) and math.isnan(rows[1]["p_holm"])     # constant and unequal: untestable
    assert rows[0]["p_holm"] == pytest.approx(rows[0]["p"])                # one testable comparison


def test_comparison_families_have_the_planned_sizes(analysis, gauntlet):
    method = [(d, o, "Phase LoRA") for d in gauntlet.DATASETS for o in gauntlet.METHODS
              if o not in ("Phase LoRA", analysis.DUAL)]
    assert len(method) == 12      # 6 other methods x 2 tasks; Phase LoRA Dual is never in the primary family


def test_tune_resumes_keeps_complete_rounds_and_refuses_other_code(gauntlet, tmp_path, monkeypatch):
    """The whole tune loop with fake training, in a temporary folder: a stopped study gives its complete rounds,
    a restart asks for the same tries, and a try trained by other code stops everything."""
    import math
    import optuna
    from phase_lora.run_config import TRAIN_CODE, code_version
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    version = code_version(TRAIN_CODE)
    monkeypatch.setattr(gauntlet, "result_path", lambda argv: tmp_path / f"{run_tag(vars(parse(argv)))}.json")
    trained = []

    def fake_execute(runs, label, dry_run):
        for argv in runs:
            s = vars(parse(argv))
            loss = (math.log10(s["lr"]) + 3) ** 2 + 0.1 * (math.log2(s["alpha"]) - 6) ** 2
            gauntlet.result_path(argv).write_text(json.dumps({
                "tag": run_tag(s), "args": s, "code_version": version, "hist": [[0, 9.0], [7, loss]],
                "best_eval": loss, "diverged_at": None, "pruned_at": None}))
            trained.append(run_tag(s))
    monkeypatch.setattr(gauntlet.run_sweep, "execute", fake_execute)
    methods, datasets = ["LoRA", "PoLAR"], ["svamp", "arc"]
    first = gauntlet.tune(EVERY, 3, datasets, methods, train=True)
    assert gauntlet.rounds(first) == 3 and len(trained) == 12
    again = gauntlet.tune(EVERY, 3, datasets, methods, train=True)
    assert again == first and len(trained) == 12, "a restart retrains nothing and asks for the same tries"
    (tmp_path / f"{first[('arc', 'PoLAR')][2]['tag']}.json").unlink()     # a stop in the middle of round 3
    partial = gauntlet.tune(EVERY, 3, datasets, methods, train=False)
    assert gauntlet.rounds(partial) == 2 and all(len(tries) == 2 for tries in partial.values())
    stale = tmp_path / f"{first[('svamp', 'LoRA')][0]['tag']}.json"
    stale.write_text(json.dumps({**json.loads(stale.read_text()), "code_version": "000000000000"}))
    with pytest.raises(SystemExit):
        gauntlet.tune(EVERY, 3, datasets, methods, train=False)
    monkeypatch.setitem(gauntlet.LEGACY_VERSIONS["train"], "000000000000", {"kinds": ["additive"]})
    with pytest.raises(SystemExit):                       # valid for its kind is not enough for the study
        gauntlet.tune(EVERY, 3, datasets, methods, train=False)
    monkeypatch.setitem(gauntlet.LEGACY_VERSIONS["train"], "000000000000", {"kinds": ["additive"], "study": True})
    assert gauntlet.tune(EVERY, 3, datasets, methods, train=False) == partial      # checked with the options


def test_pooled_effect_matches_the_main_experiments_estimator(analysis):
    import math
    rng = __import__("numpy").random.default_rng(0)
    scores = {}
    for task in ("svamp", "arc"):
        for method, shift in (("LoRA", 0.0), ("Phase LoRA", 1.0), ("DoRA", 0.0), ("PoLAR", 1.0)):
            scores[(task, method)] = list(70 + shift + rng.normal(0, 1, 5))
    result = analysis.pooled_effect(scores, [(t, o, p) for t in ("svamp", "arc")
                                             for o, p in (("LoRA", "Phase LoRA"), ("DoRA", "PoLAR"))])
    assert result["setups"] == 4 and result["effect_sd"] > 0 and result["ci95"][0] < result["effect_sd"]
    assert not result["level"]
    noise = [0.3, -1.1, 0.8, -0.2, 0.4]
    same = analysis.pooled_effect({k: [70 + x for x in noise] for k in scores},
                                  [(t, "LoRA", "Phase LoRA") for t in ("svamp", "arc")])
    assert same["effect_sd"] == pytest.approx(0.0, abs=1e-9) and same["ci95"][0] < 0 < same["ci95"][1]
    assert not math.isnan(same["p"]) and not same["level"]          # 2 setups x 5 seeds cannot show "level"
    pairs = [(scores[(t, o)], scores[(t, p)]) for t in ("svamp", "arc") for o, p in (("LoRA", "Phase LoRA"),
                                                                                       ("DoRA", "PoLAR"))]
    assert analysis.balanced_effect(pairs) == pytest.approx(result["effect_sd"])    # the permutation statistic
    assert 0 < result["p_permutation"] <= 1 and same["p_permutation"] > 0.5
    shifted = {k: [x + (3.0 if "Phase" in k[1] else 0.0) for x in v] for k, v in scores.items()}
    assert analysis.pooled_effect(shifted, [("svamp", "LoRA", "Phase LoRA"), ("arc", "LoRA", "Phase LoRA")]
                                  )["p_permutation"] < 0.05
    assert analysis.pooled_effect({k: [70.0] * 5 for k in scores}, [("svamp", "LoRA", "Phase LoRA")])["setups"] == 0


def test_riemannian_preconditioner_matches_its_formula():
    from phase_lora.train_utils import riemannian_precondition
    torch.manual_seed(0)
    a, b = torch.nn.Parameter(torch.randn(4, 6)), torch.nn.Parameter(torch.randn(5, 4))
    a.grad, b.grad = torch.randn(4, 6), torch.randn(5, 4)
    ga, gb = a.grad.clone(), b.grad.clone()
    riemannian_precondition([(a, b)], 0.1)
    eye = torch.eye(4)
    assert torch.allclose(a.grad, torch.linalg.inv(b.T @ b + 0.1 * eye) @ ga, atol=1e-5)
    assert torch.allclose(b.grad, gb @ torch.linalg.inv(a @ a.T + 0.1 * eye), atol=1e-5)


def test_new_kinds_and_options_build_and_take_a_step():
    """Phase LoRA Dual, Riemannian LoRA, LoRA+ and DeLoRA run through make_optimizer."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from phase_lora.train_utils import attach, cosine_sum, decayed
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=16)
    ids = torch.randint(0, 64, (2, 8))
    torch.manual_seed(0)
    model = attach(Qwen3ForCausalLM(cfg).requires_grad_(False), "polar", 8, 8)
    named = {n: q for n, q in model.named_parameters() if q.requires_grad}
    angles = [q for n, q in named.items() if n.rsplit(".", 1)[-1] in ("phi_a", "phi_b")]
    assert len(angles) == len(named) // 2 == 4                   # q and v: phi_a, phi_b of each
    opt = make_optimizer(list(named.values()), 1e-3, 1.0, decay=0.5,
                         decay_params=[q for n, q in named.items() if decayed(n)], schedule_sum=cosine_sum(10),
                         angles=angles, angle_lr=1e-2)
    start = {n: q.detach().clone() for n, q in named.items()}
    model(input_ids=ids, labels=ids).loss.backward()
    opt.step()
    assert all(torch.isfinite(q).all() for q in named.values())
    assert any(not torch.equal(q, start[n]) for n, q in named.items() if "rho_a" in n), "lengths moved"
    for extra in ({"lr_ratio": 4.0}, {"precond": 1e-2}, {}):
        torch.manual_seed(0)
        model = attach(Qwen3ForCausalLM(cfg).requires_grad_(False), "additive", 8, 8)
        named = {n: q for n, q in model.named_parameters() if q.requires_grad}
        params = list(named.values())
        pairs = [(q, named[n.replace(".lora_A.", ".lora_B.")]) for n, q in named.items() if ".lora_A." in n]
        opt = make_optimizer(params, 1e-3, 1.0, decay=0.5, decay_params=[q for n, q in named.items() if decayed(n)],
                             schedule_sum=cosine_sum(10),
                             fast=[q for n, q in named.items() if "lora_B" in n] if "lr_ratio" in extra else (),
                             lr_ratio=extra.get("lr_ratio"), precond_pairs=pairs if "precond" in extra else (),
                             precond=extra.get("precond"))
        model(input_ids=ids, labels=ids).loss.backward()
        opt.step()
        assert all(torch.isfinite(q).all() for q in params)
        assert any(q.abs().sum() > 0 for n, q in named.items() if "lora_B" in n), "B moved off zero"
    # DeLoRA: its bounds lambda at their own rate and decayed; A and B at lr and not decayed (they are normalised)
    torch.manual_seed(0)
    model = attach(Qwen3ForCausalLM(cfg).requires_grad_(False), "delora", 8, 8, delora_lambda=7.0)
    named = {n: q for n, q in model.named_parameters() if q.requires_grad}
    lambdas = [q for n, q in named.items() if ".delora_lambda." in n]
    assert len(lambdas) == 2 and all(q.item() == 7.0 for q in lambdas)
    assert [n for n in named if decayed(n)] == [n for n in named if ".delora_lambda." in n]
    opt = make_optimizer(list(named.values()), 1e-3, 1.0, decay=0.5,
                         decay_params=[q for n, q in named.items() if decayed(n)], schedule_sum=cosine_sum(10),
                         lambdas=lambdas, lambda_lr=5e-3)
    rates = {id(q): group["lr"] for group in opt.param_groups for q in group["params"]}
    assert all(rates[id(q)] == (5e-3 if ".delora_lambda." in n else 1e-3) for n, q in named.items())
    model(input_ids=ids, labels=ids).loss.backward()
    opt.step()
    assert all(torch.isfinite(q).all() for q in named.values())
    assert any(q.abs().sum() > 0 for n, q in named.items() if "delora_B" in n), "B moved off zero"
    with pytest.raises(ValueError):
        make_optimizer(list(named.values()), 1e-3, 1.0, lambdas=lambdas, lambda_lr=5e-3, angles=lambdas,
                       angle_lr=1e-2)


def test_forgetting_counts_less_forgetting_as_better(analysis, tmp_path, monkeypatch):
    """Phase LoRA forgetting less must give a positive effect; a missing measure waits; mixed bases stop."""
    monkeypatch.setattr(analysis, "RUNS_DIR", tmp_path)
    (tmp_path / "forgetting").mkdir()
    final, forgetting = {}, {}
    for task in ("svamp", "arc"):
        for method, level in (("LoRA", 0.10), ("Phase LoRA", 0.05)):
            for seed in range(5):
                tag = f"{task}_{method}_{seed}"
                final.setdefault((task, method), []).append({"tag": tag})
                forgetting[tag] = level + 0.002 * seed
    assert analysis.forgetting_scores(final) is None                 # nothing measured yet
    for tag, value in forgetting.items():
        (tmp_path / "forgetting" / f"{tag}.json").write_text(json.dumps({"forgetting": value, "base_nll": 2.24}))
    scores = analysis.forgetting_scores(final)
    effect = analysis.pooled_effect(scores, [(t, "LoRA", "Phase LoRA") for t in ("svamp", "arc")])
    assert effect["effect_sd"] > 0 and effect["p"] < 0.05
    (tmp_path / "forgetting" / "arc_LoRA_0.json").write_text(json.dumps({"forgetting": 0.1, "base_nll": 2.25}))
    with pytest.raises(SystemExit):
        analysis.forgetting_scores(final)
