"""Regression checks for external data training, not clinical performance."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts.train_external_spatial_model import (
    audit_manifest, choose_threshold, read_pair, select_rows, threshold_mask,
)


def make_manifest(tmp_path):
    rows = []
    for i, split in enumerate(("train", "val", "test")):
        image = np.full((32, 32), 100+i, dtype=np.uint8)
        image[4:28, 12:14] = 20+i
        labels = np.zeros_like(image)
        labels[4:16, 12:14] = 1
        labels[16:28, 12:14] = 2
        Image.fromarray(image).save(tmp_path / f"image{i}.png")
        np.save(tmp_path / f"mask{i}.npy", labels)
        rows.append(dict(image=f"image{i}.png", mask=f"mask{i}.npy",
                         acquisition=f"case{i}", split=split, foreground="labels_1_2"))
    path = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_categorical_masks_and_disjoint_manifest(tmp_path):
    path = make_manifest(tmp_path)
    rows = audit_manifest(path)
    _, mask = read_pair(tmp_path, next(rows.itertuples(index=False)))
    assert mask.dtype == bool
    assert mask.sum() == 48
    assert set(rows.split) == {"train", "val", "test"}


def test_acquisition_leakage(tmp_path):
    path = make_manifest(tmp_path)
    rows = pd.read_csv(path)
    rows.loc[1, "acquisition"] = rows.loc[0, "acquisition"]
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Acquisition leakage"):
        audit_manifest(path)


def test_duplicate_decoded_image(tmp_path):
    path = make_manifest(tmp_path)
    rows = pd.read_csv(path)
    rows.loc[1, "image"] = rows.loc[0, "image"]
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate decoded"):
        audit_manifest(path)


def test_balanced_deterministic_selection():
    rows = pd.DataFrame({"acquisition": ["a"]*10+["b"]*10+["c"]*10,
                         "image": list(range(30))})
    first = select_rows(rows, 6)
    assert Counter(row.acquisition for row in first) == {"a": 2, "b": 2, "c": 2}
    assert first == select_rows(rows, 6)


def test_small_component_filter():
    score = np.zeros((32, 32), np.float32)
    score[5:10, 5:10] = .8
    score[20, 20] = .9
    assert threshold_mask(score, .5).sum() == 25


def test_validation_threshold(monkeypatch, tmp_path):
    path = make_manifest(tmp_path)
    rows = audit_manifest(path)
    row = next(rows[rows.split == "val"].itertuples(index=False))
    _, target = read_pair(tmp_path, row)
    score = np.full(target.shape, .3, np.float32)
    score[target] = .6
    monkeypatch.setattr("scripts.train_external_spatial_model.predict_image",
                        lambda model, image: (score, target))
    threshold, curve = choose_threshold(SimpleNamespace(), tmp_path, [row])
    assert threshold == .5
    assert curve.acquisition_mean_dice.max() == 1
