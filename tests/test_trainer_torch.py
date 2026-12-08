#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nasodinn.trainer_torch import (load_torch_model, max_pool3d, nasodinn_net,  # noqa: E402
                                    train)


def test_max_pool3d_matches_torch():
    x = torch.randn(3, 5, 11, 9, 8)
    assert torch.equal(max_pool3d(x), torch.nn.functional.max_pool3d(x, 2))


def test_parameter_count_matches_keras_architecture():
    # Same architecture as the Keras model: 296 705 parameters for 11 PCs and 8 px patches
    assert sum(p.numel() for p in nasodinn_net(11, 8).parameters()) == 296705


def test_trainer_torch_runs_saves_and_reloads(sequences, tmp_path):
    torch.manual_seed(0)
    t = train([1, 9, 1], 8, max_epochs=2, batch_size=32, patience=2, regime=[2, 3],
              savemodel=str(tmp_path), device="cpu", **sequences)
    t.run()

    assert set(t.hist) == {"loss", "accuracy", "val_loss", "val_accuracy"}
    assert len(t.hist["val_accuracy"]) <= 2

    x = np.random.default_rng(0).normal(0, 1, (7, 8, 8, 8, 1)).astype("float32")
    s = np.random.default_rng(1).normal(0, 1, (7, 8)).astype("float32")
    out = t.model.predict([x, s], verbose=False)
    assert out.shape == (7, 1)
    assert np.all((out >= 0) & (out <= 1))

    path = tmp_path / "nasodinn_model_reg_2_3.pt"
    assert path.is_file()
    model2 = load_torch_model(str(path), device="cpu")
    assert np.allclose(model2.predict([x, s]), out, atol=1e-6)


def test_trainer_torch_without_snr(sequences):
    t = train([1, 9, 1], 8, max_epochs=1, batch_size=32, add_snr=False, regime=[2, 3],
              device="cpu", **sequences)
    t.run()
    x = np.zeros((3, 8, 8, 8, 1), dtype="float32")
    assert t.model.predict([x], verbose=False).shape == (3, 1)


def test_trainer_torch_rejects_small_inputs(sequences):
    small = {k: v[:, :3] for k, v in sequences.items()}
    with pytest.raises(ValueError):
        train([1, 4, 1], 8, regime=[2, 3], device="cpu", **small)
