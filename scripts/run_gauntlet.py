"""Tuning study ("gauntlet"): eight adapters, each tuned by Optuna with the same budget and search ranges, then
trained on five fresh seeds. Resumable.

  python scripts/run_gauntlet.py --phase tune       # 25 tries per method and task, seed 11
  python scripts/run_gauntlet.py --phase final      # each method's best try, seeds 12-16
  python scripts/run_gauntlet.py --phase score      # test scores of the final runs
  python scripts/run_gauntlet.py --phase all
  python scripts/run_gauntlet.py --phase forgetting   # WikiText-103 forgetting of the final runs (scripts/forgetting.py)
  python scripts/run_gauntlet.py --phase final --datasets svamp   # one dataset's final runs, the other still tuning
  python scripts/run_gauntlet.py --phase tune --dry-run           # the first round of tries, start nothing
  python scripts/run_gauntlet.py --phase tune --trials 2 --methods LoRA "Phase LoRA" --datasets svamp   # a quick test run

Optuna's sampler is deterministic for a given seed and history, so the studies are rebuilt on every start by
replaying the finished tries from their result files; only missing tries train. Tries go round by round: try k
of every method before try k + 1, so a task stopped early holds the same number of tries for every method.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY_DIR = ROOT / "runs" / "gauntlet" / "study"
# Set before phase_lora is imported: RUNS_DIR is read once at import, and every child process inherits it.
os.environ["PHASE_LORA_RUNS_DIR"] = str(STUDY_DIR)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np                                        # noqa: E402
import optuna                                             # noqa: E402
import run_sweep                                          # noqa: E402  (needs the variable above)
from phase_lora import RUNS_DIR                           # noqa: E402
from phase_lora.run_config import LEGACY_VERSIONS, TRAIN_CODE, code_version, parse, run_tag  # noqa: E402

MODEL = "qwen3-1.7b-base"
DATASETS = ["svamp", "arc"]
# method -> kind. LoRA+ (B factors faster) and Riemannian LoRA (preconditioned gradients) are PEFT's LoRA with
# another optimizer. Phase LoRA Dual is Phase LoRA with separate rates for the lengths and the phase angles.
# DeLoRA is PEFT's, by its first author.
METHODS = {"LoRA": "additive", "Phase LoRA": "polar", "DoRA": "dora", "PoLAR": "stiefel", "LoRA+": "additive",
           "Riemannian LoRA": "additive", "Phase LoRA Dual": "polar", "DeLoRA": "delora"}
TRIALS = 25
TUNE_SEED = 11                       # seeds 1-5: main experiment; 6-10: learning-rate study
FINAL_SEEDS = [12, 13, 14, 15, 16]
SAMPLER_SEED = 0
STARTS = 10                          # random starting tries, shared by every method (Optuna's default count)
RANK = 64
EPOCHS = run_sweep.EPOCHS
PRUNE_EPOCH = 1                      # a try still at the untrained dev loss after one epoch stops there
# The search space: every range is searched on a log scale and is the same for every method that has the knob.
# No range is centred on a value that a method's paper recommends.
#   lr: the rate of the zero-initialised side in every method (LoRA+: of B)
#   alpha: the update is scaled by alpha / rank; 4 to 2048 is alpha / rank from 1/16 to 32
#   decay: total shrink over the run, D = weight decay x sum of the step learning rates (exp(-D) remains)
#   lam: PoLAR's landing weight; lr_ratio: LoRA+, B's rate over A's (1 = LoRA; 2048 = the model width)
#   precond: Riemannian LoRA's damping delta; 1e-8 to 1e2 holds every value its authors used, centred on none
#   angle_lr: Phase LoRA Dual's rate of the phase angles (lr is then the rate of the lengths); searched over the lr range
#   delora_lambda: DeLoRA's start bound, in alpha's place (DeLoRA has no alpha); alpha's range, which holds every
#     value its authors used (4 to 640) and is centred on none, and alpha's random starts
#   lambda_lr: DeLoRA's rate of its bounds lambda (lr is then the rate of A and B); searched over the lr range
SPACE = {"lr": (1e-5, 1e-1), "alpha": (4.0, 2048.0), "decay": (1e-3, 3.0),
         "lam": (1e-4, 10.0), "lr_ratio": (1.0, 2048.0), "precond": (1e-8, 1e2), "angle_lr": (1e-5, 1e-1),
         "delora_lambda": (4.0, 2048.0), "lambda_lr": (1e-5, 1e-1)}
EXTRA = {"PoLAR": "lam", "LoRA+": "lr_ratio", "Riemannian LoRA": "precond", "Phase LoRA Dual": "angle_lr",
         "DeLoRA": "lambda_lr"}
SCALE = {"DeLoRA": "delora_lambda"}  # a method's knob in alpha's place; the rest tune alpha
STUDY_FILE = RUNS_DIR / "tuning.json"


def knobs(method):
    """The knobs Optuna tunes for a method, in a fixed order."""
    return ["lr", SCALE.get(method, "alpha"), "decay", *([EXTRA[method]] if method in EXTRA else [])]


def method_of(settings):
    """The method of a run, from its settings."""
    if settings["kind"] == "additive":
        return "LoRA+" if settings["lr_ratio"] is not None else (
            "Riemannian LoRA" if settings["precond"] is not None else "LoRA")
    if settings["kind"] == "polar":
        return "Phase LoRA Dual" if settings.get("angle_lr") is not None else "Phase LoRA"
    return next(method for method, kind in METHODS.items() if kind == settings["kind"])


def distributions(method):
    return {knob: optuna.distributions.FloatDistribution(*SPACE[knob], log=True) for knob in knobs(method)}


def argv_for(dataset, method, params, seed, every, prune):
    # DeLoRA does not read alpha; it is set to the rank, as in the learning-rate study
    values = {**run_sweep.FIXED, "kind": METHODS[method], "model": MODEL, "dataset": dataset, "rank": RANK,
              "alpha": params.get("alpha", RANK), "lr": params["lr"], "seed": seed, "epochs": EPOCHS,
              "eval-every": every[dataset]}
    if "decay" in params:
        values["decay"] = params["decay"]
    if "lam" in params:
        values["lam"] = params["lam"]
    if "lr_ratio" in params:
        values["lr-ratio"] = params["lr_ratio"]
    if "precond" in params:
        values["precond"] = params["precond"]
    if "angle_lr" in params:
        values["angle-lr"] = params["angle_lr"]
    if "delora_lambda" in params:
        values["delora-lambda"] = params["delora_lambda"]
    if "lambda_lr" in params:
        values["lambda-lr"] = params["lambda_lr"]
    if prune:
        values["prune-epoch"] = PRUNE_EPOCH
    return [item for key, value in values.items() for item in (f"--{key}", str(value))]


def result_path(argv):
    return RUNS_DIR / f"{run_tag(vars(parse(argv)))}.json"


def objective(result):
    """What Optuna minimises: the best dev loss, as the main experiment selects. A diverged try counts as the
    untrained dev loss, so it ranks with tries that learned nothing."""
    return result["hist"][0][1] if result["diverged_at"] is not None else result["best_eval"]


def start_settings(method):
    """The STARTS random starting tries of a method, log-uniform in SPACE. Learning rate, alpha and D come from one
    seeded generator and each extra knob from its own, so every method starts from the same lr, alpha and D. A knob
    in alpha's place (SCALE) takes alpha's starts."""
    shared = np.random.default_rng(SAMPLER_SEED).random((STARTS, 3))
    columns = {knob: shared[:, i] for i, knob in enumerate(("lr", "alpha", "decay"))}
    if method in SCALE:
        columns[SCALE[method]] = columns["alpha"]
    columns = {knob: columns[knob] for knob in knobs(method) if knob in columns}
    for knob in knobs(method):
        if knob not in columns:
            columns[knob] = np.random.default_rng([SAMPLER_SEED, list(SPACE).index(knob)]).random(STARTS)
    low_high = {knob: np.log(SPACE[knob]) for knob in columns}
    return [{knob: float(np.exp(low_high[knob][0] + u[n] * (low_high[knob][1] - low_high[knob][0])))
             for knob, u in columns.items()} for n in range(STARTS)]


def new_study(method):
    """Optuna's default TPE after the shared random starts; the same sampler seed for every study."""
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(n_startup_trials=STARTS, seed=SAMPLER_SEED))
    for params in start_settings(method):
        study.enqueue_trial(params)
    return study


def read_try(path):
    """A finished try, refused unless the current code trained it, or an older version that code_versions.json
    marks as checked with the study's options ("study": true): Optuna must never learn from two versions of the
    code. The other listed versions are not enough here, because they do not cover the study's options."""
    result = json.loads(path.read_text())
    version = result.get("code_version")
    if version != code_version(TRAIN_CODE) and LEGACY_VERSIONS["train"].get(version, {}).get("study") is not True:
        sys.exit(f"{path.name} was trained by other code ({result.get('code_version')}); delete it to retrain")
    return result


def tune(every, trials, datasets, methods, train, dry_run=False):
    """Rebuild every study from the finished tries, round by round; with train, run the missing ones.
    Without train, stop at the first round with a missing try and return the complete rounds only.
    Returns {(dataset, method): [try record, ...]}, the same number of tries for every key."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    studies = {(dataset, method): new_study(method) for dataset in datasets for method in methods}
    records = {key: [] for key in studies}
    for number in range(trials):
        asked = {}
        for (dataset, method), study in studies.items():
            trial = study.ask(distributions(method))
            argv = argv_for(dataset, method, trial.params, TUNE_SEED, every, prune=True)
            asked[(dataset, method)] = (trial, argv, result_path(argv))
        if not train and not all(path.exists() for _, _, path in asked.values()):
            return records                         # the rounds before this one are complete
        for (dataset, method), (trial, argv, path) in asked.items():
            if not path.exists():
                if dry_run:
                    print("   ", " ".join(argv))
                    continue
                run_sweep.execute([argv], f"tune {dataset} {method} {number + 1}/{trials}", False)
            result = read_try(path)
            studies[(dataset, method)].tell(trial, objective(result))
            records[(dataset, method)].append({
                "try": number + 1, "params": trial.params, "value": objective(result), "tag": result["tag"],
                "diverged": result["diverged_at"] is not None, "pruned": result.get("pruned_at") is not None})
        if dry_run:
            print("dry run: the first round only; later tries depend on the results of earlier ones")
            return records
    return records


def rounds(records):
    """Complete rounds in a tune() result."""
    return min(len(tries) for tries in records.values())


def fixed_tries(every, datasets=DATASETS, fix=False, dry_run=False, time_limit=False):
    """The tries the final runs use. The first final phase of a dataset fixes their number for that dataset: all its
    complete rounds (25 unless the time limit stopped tuning), stored in tuning.json. Later phases and the analysis
    read it from there, so the number can never be chosen after seeing results. Each dataset is fixed on its own,
    so one dataset's final runs can start while the other is still tuning. Fewer than TRIALS tries are fixed only
    with time_limit (the plan's time limit was reached), so a final phase started by mistake during tuning stops.
    A method added to a dataset whose number is already fixed must reach that same number, and is then stored too.
    Tries already fixed must replay exactly as stored."""
    records = {}
    for dataset in datasets:
        for method in METHODS:                   # one call per study: a missing try must not hide another's
            records.update(tune(every, TRIALS, [dataset], [method], train=False))
    stored = json.loads(STUDY_FILE.read_text()) if STUDY_FILE.exists() else {"rounds": {}, "studies": {}}
    fixed = dict(stored["rounds"])
    new = [dataset for dataset in datasets if dataset not in fixed]
    added = [(dataset, method) for dataset in datasets if dataset not in new for method in METHODS
             if f"{dataset}|{method}" not in stored["studies"]]
    if (new or added) and not fix:
        unfixed = new + [f"{dataset} {method}" for dataset, method in added]
        sys.exit(f"no number of tries is fixed for {', '.join(unfixed)}: run --phase final first, which fixes it")
    for dataset, method in added:
        if len(records[(dataset, method)]) < fixed[dataset]:
            sys.exit(f"{dataset} {method}: only {len(records[(dataset, method)])} of the {fixed[dataset]} fixed tries "
                     "are complete; finish tuning it")
    for dataset in datasets:
        complete = rounds({key: tries for key, tries in records.items() if key[0] == dataset})
        if dataset in new:
            if complete == 0:
                sys.exit(f"no complete round of tries for {dataset}; run --phase tune")
            if complete < TRIALS and not time_limit:
                sys.exit(f"{dataset}: only {complete} of {TRIALS} rounds of tries are complete; finish tuning, or "
                         "pass --time-limit-reached if the plan's time limit stopped it")
            fixed[dataset] = complete
        if complete < fixed[dataset]:
            sys.exit(f"{dataset}: {complete} complete rounds of tries, but {fixed[dataset]} were fixed; "
                     "were tries deleted?")
    records = {key: tries[:fixed[key[0]]] for key, tries in records.items()}
    for (dataset, method), tries in records.items():
        stored_tries = stored["studies"].get(f"{dataset}|{method}", {}).get("tries")
        if dataset not in new and (dataset, method) not in added and stored_tries != json.loads(json.dumps(tries)):
            sys.exit(f"{dataset} {method}: the tries replayed from the result files differ from {STUDY_FILE.name}; "
                     "a try was retrained or changed after its number was fixed")
    if (new or added) and not dry_run:
        write_summary(stored, {dataset: fixed[dataset] for dataset in new},
                      {key: tries for key, tries in records.items() if key[0] in new or key in added})
    return records


def best_try(tries):
    """Lowest objective; a tie goes to the earlier try."""
    return min(tries, key=lambda record: (record["value"], record["try"]))


def final_runs(every, records):
    """Each method's best try, retrained at the final seeds, seed by seed; no pruning."""
    for seed in FINAL_SEEDS:
        for (dataset, method), tries in records.items():
            yield argv_for(dataset, method, best_try(tries)["params"], seed, every, prune=False)


def write_summary(stored, fixed, records):
    """Add newly fixed datasets to tuning.json; datasets fixed before are never rewritten."""
    out = {"rounds": {**stored["rounds"], **fixed},
           "studies": {**stored["studies"], **{f"{dataset}|{method}": {"tries": tries, "best": best_try(tries)}
                                              for (dataset, method), tries in records.items()}}}
    partial = STUDY_FILE.with_name(STUDY_FILE.name + ".tmp")
    partial.write_text(json.dumps(out, indent=1))
    os.replace(partial, STUDY_FILE)


def score(runs, dry_run):
    """Greedy test scores of each final run: its best-dev weights, then its final weights."""
    paths = [str(result_path(argv)) for argv in runs]
    missing = [path for path in paths if not Path(path).exists()]
    if missing:
        sys.exit(f"{len(missing)} final runs are not finished (first: {Path(missing[0]).name}); run --phase final")
    for extra in ([], ["--final"]):
        if run_sweep.STOP.is_set():
            sys.exit("stopped")
        print(f"score{' (final weights)' if extra else ''}: {len(paths)} runs", flush=True)
        if not dry_run:
            # score_test takes the GPU lock itself and skips scores that are already current
            subprocess.run([sys.executable, str(ROOT / "scripts" / "score_test.py"), "--runs", *paths, *extra],
                           cwd=ROOT, check=True)


def forgetting(runs, dry_run):
    """The main experiment's forgetting measure for each final run (best-dev weights), against the base model
    measured on the same GPU. Results go to runs/gauntlet/study/forgetting/."""
    paths = [str(result_path(argv)) for argv in runs]
    missing = [path for path in paths if not Path(path).exists()]
    if missing:
        sys.exit(f"{len(missing)} final runs are not finished (first: {Path(missing[0]).name}); run --phase final")
    print(f"forgetting: {len(paths)} runs", flush=True)
    if not dry_run:
        subprocess.run(["flock", run_sweep.GPU_LOCK, sys.executable, str(ROOT / "scripts" / "forgetting.py"),
                        "--runs", *paths], cwd=ROOT, check=True)


def check_runs_dir():
    """Stop if the package was imported before this module set the runs directory."""
    if not (RUNS_DIR == run_sweep.RUNS_DIR == STUDY_DIR):
        sys.exit(f"runs directory is {RUNS_DIR}, not {STUDY_DIR}: import run_gauntlet before phase_lora")


def main():
    check_runs_dir()
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["tune", "final", "score", "all", "forgetting"], required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--time-limit-reached", action="store_true",
                   help="final phase only: fix fewer than 25 tries because the plan's time limit stopped tuning")
    p.add_argument("--trials", type=int, default=TRIALS, help="fewer tries for a quick test run; the design has 25")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    a = p.parse_args()
    if a.phase != "tune" and (a.trials != TRIALS or a.methods != list(METHODS)):
        p.error("--trials and --methods are for the tune phase only")
    for stop_signal in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        if signal.getsignal(stop_signal) != signal.SIG_IGN:
            signal.signal(stop_signal, lambda _number, _frame: run_sweep.STOP.set())
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / "logs").mkdir(exist_ok=True)
    every = run_sweep.eval_every(MODEL)
    if a.phase in ("tune", "all"):
        records = tune(every, a.trials, a.datasets, a.methods, train=True, dry_run=a.dry_run)
        if a.dry_run:
            return
    if a.phase in ("final", "score", "all", "forgetting"):
        records = fixed_tries(every, a.datasets, fix=a.phase in ("final", "all"), dry_run=a.dry_run,
                              time_limit=a.time_limit_reached)
        runs = list(final_runs(every, records))
        if a.phase in ("final", "all"):
            run_sweep.execute(runs, "final", a.dry_run)
        if a.phase in ("score", "all"):
            score(runs, a.dry_run)
        if a.phase == "forgetting":
            forgetting(runs, a.dry_run)


if __name__ == "__main__":
    main()
