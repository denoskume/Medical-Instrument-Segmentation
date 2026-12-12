"""Validate independent spatial inference without temporal annotations."""
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from fluoroscopy.data.spatial_inputs import decode_image, decode_mask
from fluoroscopy.learning.spatial import appearance_features, fit_spatial_model, predict_image, save_model, load_spatial_model


def payload(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def sample(seed, direction):
    rng = np.random.default_rng(seed)
    image = rng.integers(140,200,(48,48),dtype=np.uint8)
    mask = np.zeros(image.shape,bool)
    mask[8:40,21:24] = True
    image[mask] = 15
    return np.rot90(image,direction), np.rot90(mask,direction)


def test_image_mask_contract():
    image, mask = sample(1,0)
    decoded = decode_image(payload(image))
    assert decoded.shape == image.shape
    np.testing.assert_array_equal(decode_mask(payload(mask.astype(np.uint8)*255), image.shape,"white"),mask)
    np.testing.assert_array_equal(decode_mask(payload((~mask).astype(np.uint8)*255), image.shape,"black"),mask)
    with pytest.raises(ValueError):
        decode_mask(payload(image),image.shape,"white")
    assert appearance_features(decoded).shape == (48,48,23)


def test_new_image_prediction(tmp_path):
    model = fit_spatial_model([sample(1,0),sample(2,1)],rotations=(0,1))
    save_model(model,tmp_path,{"scope":"synthetic fixture","training_images":2})
    model, _ = load_spatial_model(tmp_path)
    image, truth = sample(3,2)
    score, mask = predict_image(model,image)
    assert score.shape == mask.shape == image.shape
    assert np.isfinite(score).all() and score.min() >= 0 and score.max() <= 1
    assert (mask & truth).sum() > 0
    assert not predict_image(model,np.full(image.shape,100))[1].any()


def test_appearance_equivalence():
    from fluoroscopy.backends import use_backend
    from fluoroscopy.learning.features import extract_pixel_features
    from fluoroscopy.learning.spatial import normalize_image, INDICES
    image, _ = sample(5,1)
    normalized = normalize_image(image)
    with use_backend("opencv"):
        expected = extract_pixel_features(normalized,normalized)[...,INDICES]
    np.testing.assert_array_equal(appearance_features(image),expected)
