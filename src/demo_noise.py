"""Demonstration corruption for the Lab 2 experiment E5 (the In-Context Assumption).

Section 3.2 of the paper rests SDFT on the In-Context Assumption: the model
conditioned on a demonstration ``c`` behaves like the optimal next policy
(Eq. 4). Its first condition, *optimality*, needs a demonstration that is
actually about the question. E5 breaks that condition on purpose: a fraction
``p`` of the examples gets the demonstration of *another* question, and we
measure how the teacher (val accuracy with the demonstration in context), SDFT
and SFT react as ``p`` grows.

The corruption is a derangement inside the chosen subset: every chosen example
receives the demonstration of a different chosen example, so the pool of
demonstrations is unchanged (same lengths, same style, same answer-letter
distribution) and only the pairing between question and demonstration breaks.
The gold ``answer`` is never touched, so scores always use the true label.
"""

import random
from typing import Any, Dict, List

Example = Dict[str, Any]


def corrupt_demonstrations(examples: List[Example], p: float, seed: int = 0) -> List[Example]:
    """Replace the demonstration of a fraction ``p`` of the examples with another example's.

    Parameters
    ----------
    examples : list of dict
        Examples from :func:`data_loader.get_dataset` (train or val split).
    p : float
        Fraction of the examples that have a demonstration to corrupt, in [0, 1].
    seed : int
        Seed of the choice of corrupted examples and of their pairing.

    Returns
    -------
    list of dict
        Copies of the examples with two extra keys: ``demo_corrupted`` (bool) and
        ``demo_source_id`` (id of the example the demonstration came from, or the
        example's own id). The input list is not modified.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"demo_noise must be in [0, 1], got {p}")
    out = [dict(ex, demo_corrupted=False, demo_source_id=ex["id"]) for ex in examples]
    pool = [i for i, ex in enumerate(examples) if ex.get("demonstration")]
    k = int(round(p * len(pool)))
    if p > 0.0:
        k = max(k, 2)  # one example alone cannot receive "another" demonstration
    if k < 2 or len(pool) < 2:
        return out
    chosen = random.Random(seed).sample(pool, min(k, len(pool)))
    # Cyclic shift over a random order: example chosen[j] gets the demonstration of chosen[j + 1].
    # No example keeps its own demonstration, and every demonstration is used exactly once.
    for j, i in enumerate(chosen):
        src = chosen[(j + 1) % len(chosen)]
        out[i]["demonstration"] = examples[src]["demonstration"]
        out[i]["demo_corrupted"] = True
        out[i]["demo_source_id"] = examples[src]["id"]
    return out
