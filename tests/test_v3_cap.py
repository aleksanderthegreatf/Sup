import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uk_math_wiki_agent_v3 as v3

TEXT = ("The United Kingdom is made up of England, Scotland, Wales and Northern Ireland. "
        "London is the capital city. Isaac Newton formulated the laws of motion. ") * 60


@pytest.fixture()
def corpus(tmp_path):
    p = tmp_path / "corpus.txt"
    p.write_text(TEXT, encoding="utf-8")
    return str(p)


def test_train_then_cap_preserves_progress(corpus, tmp_path):
    ckpt = str(tmp_path / "v3.pt")
    torch.manual_seed(0)
    v3.train_model(ckpt, steps=3, batch_size=4, corpus_file=corpus, total_steps=5)
    first = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert first["steps_done"] == 3

    v3.train_model(ckpt, steps=500, batch_size=4, corpus_file=corpus, total_steps=5)
    clamped = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert clamped["steps_done"] == 5, "must clamp exactly to cap, never overshoot"

    state_before = clamped["model_state"]
    v3.train_model(ckpt, steps=500, batch_size=4, corpus_file=corpus, total_steps=5)
    after = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert after["steps_done"] == 5, "completed run must be a no-op"
    assert set(after["model_state"]) == set(state_before)
    for k in state_before:
        assert torch.equal(state_before[k], after["model_state"][k]), \
            "no-op must not touch weights"


def test_completed_run_skips_corpus_fetch(corpus, tmp_path, monkeypatch):
    ckpt = str(tmp_path / "v3.pt")
    torch.manual_seed(0)
    v3.train_model(ckpt, steps=2, batch_size=4, corpus_file=corpus, total_steps=2)
    assert torch.load(ckpt, map_location="cpu", weights_only=False)["steps_done"] == 2

    def boom(*a, **k):
        raise AssertionError("completed run must not build the corpus")

    monkeypatch.setattr(v3, "build_training_corpus", boom)
    v3.train_model(ckpt, steps=10, batch_size=4, corpus_file=corpus, total_steps=2)
    after = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert after["steps_done"] == 2, "no-op must leave the checkpoint alone"
    assert after["tokenizer_hash"] == torch.load(
        ckpt, map_location="cpu", weights_only=False)["tokenizer_hash"]
