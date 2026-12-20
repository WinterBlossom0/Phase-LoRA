"""The adapters on the Hugging Face Hub: every reported run has exactly one folder, under the right method name."""
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import hub_adapters as hub  # noqa: E402

STORED = (ROOT / "runs" / "score_all.txt").exists() and all(path.is_dir() for path in hub.STUDIES.values())


def test_study_method_names():
    base = {"kind": "additive", "precond": None, "lr_ratio": None, "angle_lr": None}
    assert hub.study_method(base) == "lora"
    assert hub.study_method({**base, "precond": 1e-6}) == "riemannian-lora"
    assert hub.study_method({**base, "lr_ratio": 8.0}) == "lora-plus"
    assert hub.study_method({**base, "kind": "polar"}) == "phase-lora"
    assert hub.study_method({**base, "kind": "polar", "angle_lr": 1.5}) == "phase-lora-dual"
    assert hub.study_method({**base, "kind": "delora"}) == "delora"
    assert set(hub.STUDY_METHODS) >= {hub.study_method({**base, "kind": k}) for k in ("dora", "stiefel")}


def test_study_rate_undoes_the_lora_plus_ratio():
    assert hub.study_rate({"lr": 8e-3, "lr_ratio": 8.0}) == 1e-3
    assert hub.study_rate({"lr": 3e-4, "lr_ratio": None}) == 3e-4


@pytest.mark.skipif(not STORED, reason="needs the stored runs")
def test_every_reported_adapter_has_one_folder():
    entries = hub.adapters()
    counts = Counter(study for study, *_ in entries)
    assert counts == {None: 360, "lr-study": 480, "tuned": 80}
    places = [place for *_, place in entries]
    assert len(set(places)) == len(places)
    # each study cell holds five seeds
    cells = Counter(place.parent for study, _, _, place in entries if study is not None)
    assert set(cells.values()) == {5}


@pytest.mark.skipif(not STORED or not any((ROOT / "runs").glob("*.pt")), reason="needs the trained weights (not in git)")
def test_every_reported_adapter_has_its_weights():
    assert all(weights.exists() for _, _, weights, _ in hub.adapters())


def test_load_rejects_unknown_studies():
    with pytest.raises(ValueError):
        hub.load("any/repo", "qwen3-1.7b-base", "svamp", "lora", study="lr_study")
    with pytest.raises(ValueError):
        hub.load("any/repo", "qwen3-1.7b-base", "svamp", "lora", study="lr-study", lr=None)
