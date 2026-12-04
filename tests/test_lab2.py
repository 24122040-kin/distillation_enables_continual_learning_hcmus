"""Tests for the Lab 2 additions: demonstration corruption (E5) and run naming (CPU only, no model).

Run with ``pytest tests/`` from the repository root. The tests that load the
official data need ``datasets`` and download it on the first run.
"""

import argparse
import os
import sys
from collections import Counter

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from demo_noise import corrupt_demonstrations  # noqa: E402


def _toy(n, with_demo=True):
    return [{"id": f"x{i}", "question": f"q{i}", "demonstration": f"d{i}" if with_demo else None, "answer": i}
            for i in range(n)]


@pytest.mark.parametrize("p", [0.25, 0.5, 1.0])
def test_corruption_fraction_and_derangement(p):
    ex = _toy(40)
    out = corrupt_demonstrations(ex, p, seed=3)
    bad = [o for o in out if o["demo_corrupted"]]
    assert len(bad) == round(p * 40)
    for o in bad:  # never its own demonstration, and the source id says where it came from
        assert o["demonstration"] != f"d{o['answer']}"
        assert o["demonstration"] == f"d{o['demo_source_id'][1:]}"
    for o in out:
        if not o["demo_corrupted"]:
            assert o["demonstration"] == f"d{o['answer']}" and o["demo_source_id"] == o["id"]
    # The pool of demonstrations is a permutation of the original one.
    assert Counter(o["demonstration"] for o in out) == Counter(e["demonstration"] for e in ex)


def test_corruption_keeps_labels_and_input():
    ex = _toy(10)
    out = corrupt_demonstrations(ex, 1.0, seed=0)
    assert [o["answer"] for o in out] == list(range(10))
    assert [o["question"] for o in out] == [e["question"] for e in ex]
    assert all(e["demonstration"] == f"d{i}" for i, e in enumerate(ex))  # input not modified


def test_corruption_is_deterministic_and_seeded():
    ex = _toy(30)
    a = corrupt_demonstrations(ex, 0.5, seed=1)
    b = corrupt_demonstrations(ex, 0.5, seed=1)
    c = corrupt_demonstrations(ex, 0.5, seed=2)
    assert a == b
    assert [o["demonstration"] for o in a] != [o["demonstration"] for o in c]


def test_corruption_edge_cases():
    assert not any(o["demo_corrupted"] for o in corrupt_demonstrations(_toy(5), 0.0))
    assert sum(o["demo_corrupted"] for o in corrupt_demonstrations(_toy(5), 0.01)) == 2  # at least a pair
    assert not any(o["demo_corrupted"] for o in corrupt_demonstrations(_toy(5, with_demo=False), 1.0))
    with pytest.raises(ValueError):
        corrupt_demonstrations(_toy(5), 1.5)


def test_run_dir_name_unchanged_without_noise():
    """Lab 1 checkpoints keep their directory names (resume and evaluation scripts rely on them)."""
    pytest.importorskip("peft")
    pytest.importorskip("wandb")
    from sdft_trainer import run_dir_name

    a = argparse.Namespace(model_name="Qwen/Qwen2.5-3B-Instruct", task="science", max_train=352,
                           ema_alpha=0.01, kl_mode="forward", seed=42, demo_noise=0.0)
    assert run_dir_name(a) == "sdft_science_Qwen2.5-3B-Instruct_n352_ema0.01_forward_s42"
    a.demo_noise, a.kl_mode = 0.5, "reverse"
    assert run_dir_name(a) == "sdft_science_Qwen2.5-3B-Instruct_n352_ema0.01_reverse_noise0.5_s42"


def test_get_dataset_noise_hits_same_train_examples():
    """SFT and SDFT read the same corrupted training examples; test is never touched."""
    pytest.importorskip("datasets")
    from data_loader import get_dataset

    clean_train, clean_val, clean_test = get_dataset("science", max_train=352, source="github")
    train, val, test = get_dataset("science", max_train=352, source="github", demo_noise=0.5)
    again, _, _ = get_dataset("science", max_train=352, source="github", demo_noise=0.5)
    assert [e["id"] for e in train] == [e["id"] for e in clean_train]
    assert [e["demonstration"] for e in train] == [e["demonstration"] for e in again]
    assert sum(e["demo_corrupted"] for e in train) == 176
    assert sum(e["demo_corrupted"] for e in val) == round(0.5 * len(clean_val))
    assert [e["answer"] for e in train] == [e["answer"] for e in clean_train]
    assert test == clean_test
