"""Learning-rate study: LoRA and Phase LoRA at six learning rates, five seeds each. Resumable.

  python scripts/run_lr_study.py --phase train          # the 120 training runs
  python scripts/run_lr_study.py --phase score          # test scores of the best-dev and the final weights
  python scripts/run_lr_study.py --phase all
  python scripts/run_lr_study.py --phase all --dry-run  # list what is left, start nothing
  python scripts/run_lr_study.py --phase train --only-seed 6 --only-lr 1e-3 3e-2   # a subset

The plan, fixed before the first run: docs/lr_study_plan.md. Every setting other than the learning rate is the
setting of the main experiment (scripts/run_sweep.py). Results go to runs/lr_study/, apart from the main runs.
"""

import argparse
import json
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
KINDS = ["additive", "polar"]                             # LoRA, Phase LoRA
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
                for kind in KINDS:
                    yield run_sweep.argv_for(MODEL, dataset, kind, RANK, lr, None, seed, EPOCHS, every[dataset])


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
