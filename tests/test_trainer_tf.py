#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from nasodinn.trainer_tf import train  # noqa: E402


def test_trainer_tf_runs_and_predicts(sequences, tmp_path):
    t = train([1, 9, 1], 8, max_epochs=2, batch_size=32, patience=2, regime=[2, 3],
              savemodel=str(tmp_path), **sequences)
    t.run()

    assert len(t.hist.history["val_accuracy"]) <= 2
    assert (tmp_path / "nasodinn_model_reg_2_3.keras").is_file()

    x = np.random.default_rng(0).normal(0, 1, (7, 8, 8, 8, 1)).astype("float32")
    s = np.random.default_rng(1).normal(0, 1, (7, 8)).astype("float32")
    out = t.model.predict([x, s], verbose=False)
    assert out.shape == (7, 1)
    assert np.all((out >= 0) & (out <= 1))


def test_trainer_tf_without_snr(sequences):
    t = train([1, 9, 1], 8, max_epochs=1, batch_size=32, add_snr=False, regime=[2, 3], **sequences)
    t.run()
    x = np.zeros((3, 8, 8, 8, 1), dtype="float32")
    assert t.model.predict([x], verbose=False).shape == (3, 1)


def test_trainer_tf_rejects_small_inputs(sequences):
    small = {k: (v[:, :3] if v.ndim == 2 else v[:, :3]) for k, v in sequences.items()}
    with pytest.raises(ValueError):
        train([1, 4, 1], 8, regime=[2, 3], **small)
