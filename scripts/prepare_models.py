"""Fetch the base models into the Hugging Face cache, pinned to the revisions every run used, check their weights,
and link models/<name> to the cached snapshot, so other projects that use the same model share one copy.

  python scripts/prepare_models.py                     # every model
  python scripts/prepare_models.py lfm3-1.7b-base      # chosen models

A model already in the cache at its revision is not downloaded again. A plain folder at models/<name> is replaced by
the link once the cached weights match.
"""

import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing

from huggingface_hub import snapshot_download

from phase_lora import MODEL_DIR

# local name -> (Hub repository, commit, sha256 of model.safetensors); from the download records of the runs' models
MODELS = {
    "qwen3-0.6b-base": ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
                        "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"),
    "qwen3-1.7b-base": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
                        "6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841"),
    "lfm3-1.7b-base": ("LiquidAI/LFM3-1.7B-Base", "7bca5038823c0d0f14efe06439109354a10e014c",
                       "61a3f541d65b03a2180d08964bf0d55e349463a2706032814d455ae046bc8b59"),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    names = sys.argv[1:] or list(MODELS)
    unknown = sorted(set(names) - set(MODELS))
    if unknown:
        sys.exit(f"unknown models {unknown}; known: {sorted(MODELS)}")
    MODEL_DIR.mkdir(exist_ok=True)
    for name in names:
        repository, revision, expected = MODELS[name]
        try:                                     # the cached snapshot, without a network call
            snapshot = Path(snapshot_download(repository, revision=revision, local_files_only=True))
        except Exception:                        # not cached yet (huggingface_hub raises several error types)
            snapshot = Path(snapshot_download(repository, revision=revision))
        if sha256(snapshot / "model.safetensors") != expected:
            sys.exit(f"{name}: cached weights do not match sha256 {expected}")
        link = MODEL_DIR / name
        if link.is_symlink() and link.resolve() == snapshot.resolve():
            print(f"{name}: linked to the cache, weights match")
            continue
        if link.is_symlink():
            link.unlink()
        elif link.is_dir():
            shutil.rmtree(link)          # an old full copy; the cache now holds the same files
        link.symlink_to(snapshot, target_is_directory=True)
        print(f"{name}: {repository}@{revision[:12]} in the cache, weights match, linked at {link}")


if __name__ == "__main__":
    main()
