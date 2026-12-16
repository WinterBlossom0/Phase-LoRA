"""One run's settings and file name, shared by train_compare.py and run_sweep.py."""

import argparse
import hashlib
import json

from .paths import ROOT
from .train_utils import EVAL_SPLIT

# The files whose content decides what a training run computes, and what a score is.
TRAIN_CODE = sorted((ROOT / "src" / "phase_lora").glob("*.py")) + [ROOT / "scripts" / "train_compare.py"]
SCORE_CODE = TRAIN_CODE + [ROOT / "scripts" / "score_test.py"]


def code_version(files):
    """Hash of the given source files. Stored in every result, so a sweep resumed after
    a code change cannot silently mix results from two versions of the code."""
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]


# Older code versions whose results stay valid for some kinds or datasets, with the reason.
# Kept outside the hashed files, so recording an entry does not change the hash it refers to.
LEGACY_VERSIONS = json.loads((ROOT / "code_versions.json").read_text())


def train_version_ok(version, kind):
    """The run was trained by the current code, or by a recorded older version valid for its kind."""
    return version == code_version(TRAIN_CODE) or kind in LEGACY_VERSIONS["train"].get(version, {}).get("kinds", [])


KINDS = ["additive", "polar", "dora", "phase_dora", "stiefel", "phase_stiefel", "delora"]
LAM_KINDS = ("stiefel", "phase_stiefel")


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=KINDS, required=True)
    # No defaults. Every value that shapes a run is named on the command line, so
    # no arm can silently inherit a different setting than the arm it is compared to.
    p.add_argument("--model", required=True, help="folder name under models/, e.g. qwen3-0.6b-base")
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--train", type=int, required=True, help="train examples, clamped to the split size")
    p.add_argument("--eval", type=int, required=True, help="eval examples")
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--eval-every", type=int, required=True)
    p.add_argument("--max-tokens", type=int, required=True,
                   help="tokens per batch, padding included; the row count per batch varies "
                        "with row length and no row is ever cut")
    p.add_argument("--grad-ckpt", choices=["on", "off"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--dataset", choices=list(EVAL_SPLIT), required=True)
    p.add_argument("--clip", type=float, required=True, help="max gradient norm")
    p.add_argument("--patience", type=int, required=True,
                   help="stop after this many evals with no new best (0 disables)")
    p.add_argument("--lam", type=float, default=None,
                   help="PoLAR landing penalty; required for stiefel kinds, meaningless for the rest")
    # Options added for the tuning study (scripts/run_gauntlet.py). Unset, a run is exactly a run of the main
    # experiment, and its file name stays the same (see run_tag).
    p.add_argument("--decay", type=float, default=None,
                   help="AdamW decay as the total shrink over the run, D = weight decay x sum of the learning "
                        "rates of all steps, on the parameters that set the update's size; unset: Adam, no decay")
    p.add_argument("--lr-ratio", type=float, default=None,
                   help="LoRA+ (additive kind only): --lr is the rate of LoRA's B factor, A trains at --lr / ratio")
    p.add_argument("--precond", type=float, default=None,
                   help="Riemannian preconditioned LoRA (additive kind only): the damping delta of the r x r "
                        "preconditioners (B^T B + delta I)^-1 and (A A^T + delta I)^-1")
    p.add_argument("--angle-lr", type=float, default=None,
                   help="Phase LoRA Dual (polar kind only): the phase angles train at this rate, "
                        "the lengths at --lr")
    p.add_argument("--delora-lambda", type=float, default=None,
                   help="DeLoRA (delora kind only): the start value of its learnable bound lambda; "
                        "unset: train_utils.DELORA_LAMBDA")
    p.add_argument("--lambda-lr", type=float, default=None,
                   help="DeLoRA (delora kind only): lambda trains at this rate, the factors A and B at --lr; "
                        "unset: lambda trains at --lr")
    p.add_argument("--prune-epoch", type=int, default=None,
                   help="stop at the first dev eval at or after this epoch if the dev loss has not yet "
                        "improved on the untrained model's")
    return p


def parse(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.kind in LAM_KINDS and args.lam is None:
        p.error(f"--lam is required for --kind {args.kind}")
    if args.lr_ratio is not None and args.kind != "additive":
        p.error("--lr-ratio (LoRA+) needs --kind additive")
    if args.precond is not None and (args.kind != "additive" or args.lr_ratio is not None):
        p.error("--precond (Riemannian preconditioned LoRA) needs --kind additive and no --lr-ratio")
    if args.angle_lr is not None and args.kind != "polar":
        p.error("--angle-lr (Phase LoRA Dual) needs --kind polar")
    if (args.delora_lambda is not None or args.lambda_lr is not None) and args.kind != "delora":
        p.error("--delora-lambda and --lambda-lr (DeLoRA) need --kind delora")
    return args


# Added after the main experiment: left out of the hash while unset, so older runs keep their file names.
OPTIONAL = ("decay", "lr_ratio", "precond", "prune_epoch", "angle_lr", "delora_lambda", "lambda_lr")


def run_tag(settings):
    """File stem for one run: readable fields, then a hash of every setting, so two
    runs that differ in any setting can never share, and overwrite, one file."""
    lam = f"_lam{settings['lam']}" if settings["kind"] in LAM_KINDS else ""
    hashed = {key: value for key, value in settings.items() if not (key in OPTIONAL and value is None)}
    digest = hashlib.sha256(json.dumps(hashed, sort_keys=True).encode()).hexdigest()[:10]
    return (f"{settings['kind']}_r{settings['rank']}_lr{settings['lr']}_e{settings['epochs']}{lam}"
            f"_{settings['dataset']}_{settings['model']}_s{settings['seed']}_{digest}")
