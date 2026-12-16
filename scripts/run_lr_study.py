"""Learning-rate study: LoRA and Phase LoRA at six learning rates, five seeds each; DoRA, PoLAR, Riemannian LoRA,
LoRA+, Phase LoRA Dual and DeLoRA added after the first results. Resumable.

  python scripts/run_lr_study.py --phase train          # the 480 training runs
  python scripts/run_lr_study.py --phase score          # test scores of the best-dev and the final weights
  python scripts/run_lr_study.py --phase all
  python scripts/run_lr_study.py --phase all --dry-run  # list what is left, start nothing
  python scripts/run_lr_study.py --phase train --only-seed 6 --only-lr 1e-3 3e-2   # a subset

The plan, fixed before the first run: docs/lr_study_plan.md. Every setting other than the learning rate is the
setting of the main experiment (scripts/run_sweep.py); PoLAR's landing weight, Riemannian LoRA's damping,
LoRA+'s rate ratio and DeLoRA's start bound are fixed at their authors' values; Phase LoRA Dual's angle rate is
fixed at the owner's value. Results go to runs/lr_study/, apart from the main runs.
"""

import argparse
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY_DIR = ROOT / "runs" / "lr_study"
# Set before phase_lora is imported: RUNS_DIR is read once at import, and every child process inherits it.
os.environ["PHASE_LORA_RUNS_DIR"] = str(STUDY_DIR)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_sweep                                          # noqa: E402  (needs the variable above)
from phase_lora import RUNS_DIR                           # noqa: E402
from phase_lora.run_config import parse, run_tag          # noqa: E402

MODEL = "qwen3-1.7b-base"
DATASETS = ["svamp", "arc"]
# the study's methods, named by their kind: LoRA, Phase LoRA; DoRA, PoLAR, Riemannian LoRA, LoRA+, Phase LoRA
# Dual and DeLoRA added after the results. "riemannian" and "loraplus" are not kinds of their own: both are the
# additive kind (PEFT's LoRA), with the Riemannian preconditioner on (--precond) or with B's rate a multiple of A's
# (--lr-ratio).
# "dual" is the polar kind with the phase angles at their own rate (--angle-lr).
METHODS = ["additive", "polar", "dora", "stiefel", "riemannian", "loraplus", "dual", "delora"]
# PoLAR's landing weight: the value its authors use for language models (arXiv 2506.03133, appendix G.1 and F.5;
# their official run scripts); only the learning rate varies in this study
POLAR_LAMBDA = 5e-3
# Riemannian LoRA's damping delta: the value its authors state for their language-generation runs (arXiv 2402.02347,
# appendix E.1.1) and the default of the scaled AdamW in their official code (GPT2/.../optimizer.py, Mistral-7B/
# mistral/custom_optimizer.py)
RIEMANNIAN_DAMPING = 1e-6
# LoRA+'s ratio of B's rate to A's: the paper's value for LoRA's own start, B = 0 ("Init[1]"): "of order 2^2-2^3"
# (arXiv 2402.12354, section 5.3), and the best Llama-7b ratio with that start, 8 (figure 18b). As in the paper and
# its code, the study's learning rate is A's rate and B trains at ratio x that rate. train_compare.py takes B's rate
# as --lr and trains A at --lr / --lr-ratio, so the study passes --lr as the swept rate x the ratio.
LORAPLUS_RATIO = 8.0
# Phase LoRA Dual's angle rate: 90 degrees, the owner's value, in radians (the unit of the phase angles), the same
# at every swept rate; the study's learning rate is the rate of the lengths.
DUAL_ANGLE_LR = math.pi / 2
LEARNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
# Fresh seeds: seeds 1-5 would repeat the main runs at 1e-3 exactly, and seed 1 shares its start and data order
# with the grid search that suggested this study.
SEEDS = [6, 7, 8, 9, 10]
RANK = 64
EPOCHS = run_sweep.EPOCHS


def design(every, seeds=SEEDS, learning_rates=LEARNING_RATES):
    """argv of every run, seed by seed, so a stopped study still holds complete seeds."""
    for seed in seeds:
        for dataset in DATASETS:
            for lr in learning_rates:
                for method in METHODS:
                    kind = {"riemannian": "additive", "loraplus": "additive", "dual": "polar"}.get(method, method)
                    lam = POLAR_LAMBDA if kind == "stiefel" else None
                    rate = lr * LORAPLUS_RATIO if method == "loraplus" else lr
                    argv = run_sweep.argv_for(MODEL, dataset, kind, RANK, rate, lam, seed, EPOCHS, every[dataset])
                    if method == "riemannian":
                        argv += ["--precond", str(RIEMANNIAN_DAMPING)]
                    if method == "loraplus":
                        argv += ["--lr-ratio", str(LORAPLUS_RATIO)]
                    if method == "dual":
                        argv += ["--angle-lr", str(DUAL_ANGLE_LR)]
                    yield argv


def method_of(settings):
    """The study's name for a run's method: its kind, "riemannian" for the additive kind with --precond,
    "loraplus" for the additive kind with --lr-ratio, or "dual" for the polar kind with --angle-lr."""
    if settings.get("angle_lr") is not None:
        return "dual"
    if settings.get("precond") is not None:
        return "riemannian"
    if settings.get("lr_ratio") is not None:
        return "loraplus"
    return settings["kind"]


def swept_lr(settings):
    """The study's learning rate of a run: --lr, or for LoRA+ A's rate --lr / --lr-ratio, as the grid value."""
    rate = settings["lr"] / settings["lr_ratio"] if settings.get("lr_ratio") is not None else settings["lr"]
    return next(lr for lr in LEARNING_RATES if math.isclose(lr, rate, rel_tol=1e-9))


def result_path(argv):
    return RUNS_DIR / f"{run_tag(vars(parse(argv)))}.json"


def score(runs, dry_run):
    """Greedy test scores of each finished run: its best-dev weights, then its final weights."""
    paths = [str(result_path(argv)) for argv in runs]
    missing = [path for path in paths if not Path(path).exists()]
    if missing:
        sys.exit(f"{len(missing)} training runs are not finished (first: {Path(missing[0]).name}); run --phase train")
    for extra in ([], ["--final"]):
        if run_sweep.STOP.is_set():
            sys.exit("stopped")
        command = [sys.executable, str(ROOT / "scripts" / "score_test.py"), "--runs", *paths, *extra]
        print(f"score{' (final weights)' if extra else ''}: {len(paths)} runs", flush=True)
        if dry_run:
            continue
        # score_test takes the GPU lock itself and skips scores that are already current
        subprocess.run(command, cwd=ROOT, check=True)


def check_runs_dir():
    """Stop if the package was imported before this module set the runs directory: the study's runs would mix
    with the main experiment's."""
    if not (RUNS_DIR == run_sweep.RUNS_DIR == STUDY_DIR):
        sys.exit(f"runs directory is {RUNS_DIR}, not {STUDY_DIR}: import run_lr_study before phase_lora")


def main():
    check_runs_dir()
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["train", "score", "all"], required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only-seed", nargs="+", type=int, help="a subset of the seeds")
    p.add_argument("--only-lr", nargs="+", type=float, help="a subset of the learning rates")
    a = p.parse_args()
    seeds = a.only_seed or SEEDS
    learning_rates = a.only_lr or LEARNING_RATES
    unknown = [x for x in seeds if x not in SEEDS] + [x for x in learning_rates if x not in LEARNING_RATES]
    if unknown:
        p.error(f"not in the design: {unknown}")
    for stop_signal in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        if signal.getsignal(stop_signal) != signal.SIG_IGN:
            signal.signal(stop_signal, lambda _number, _frame: run_sweep.STOP.set())
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    every = run_sweep.eval_every(MODEL)
    runs = list(design(every, seeds, learning_rates))
    if a.phase in ("train", "all"):
        run_sweep.execute(runs, "train", a.dry_run)
    if a.phase in ("score", "all"):
        score(runs, a.dry_run)


if __name__ == "__main__":
    main()
