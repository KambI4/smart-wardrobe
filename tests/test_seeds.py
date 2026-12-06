import json

import pytest
import torch

from backend.config import ROOT
from scripts.seeds import bootstrap_difference, hits, load, mcnemar_exact, projected, train

BASE = ROOT / "experiments/comparison-001"


def test_mcnemar_exact_matches_binomial():
    assert mcnemar_exact(17, 4) == pytest.approx(2 * 7547 / 2 ** 21)
    assert mcnemar_exact(3, 3) == 1
    assert mcnemar_exact(0, 0) == 1


def test_bootstrap_interval_of_identical_models_is_zero():
    import numpy as np
    same = np.array([1, 0, 1, 1, 0])
    assert bootstrap_difference(same, same, 100, 0, .95) == (0., 0.)


def test_seed_42_reproduces_comparison_001():
    config = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    try:
        train_part, val, test = (load(BASE, split) for split in ("train", "val", "test"))
        model, log, epoch, val_recall = train(config, train_part, val, 42)
    finally:
        torch.use_deterministic_algorithms(False)
    saved = json.loads((BASE / "training.json").read_text(encoding="utf-8"))
    assert [e["validation_recall5"] for e in log] == pytest.approx([e["validation_recall5"] for e in saved])
    assert epoch == json.loads((BASE / "selection.json").read_text())["epoch"] == 5
    assert hits(test, projected(model, test))[0] == pytest.approx(123 / 150)
    reference = torch.load(BASE / "adapter.pt", weights_only=True)["state_dict"]
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, reference[key], atol=1e-4, rtol=0)
