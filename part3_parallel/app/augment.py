"""Одинаковые преобразования для двух режимов обработки."""

import numpy as np
from PIL import Image


def augment(index, frame, seed):
    """По index, кадру frame и seed вернуть исходник и две новые версии."""
    rng = np.random.default_rng([seed, index])
    image = Image.fromarray(frame)
    rotated = image.rotate(
        rng.uniform(-15, 15), resample=Image.Resampling.BILINEAR
    )
    noisy = np.fliplr(frame) + rng.normal(0, 0.035, frame.shape)
    return np.stack((frame, np.asarray(rotated), np.clip(noisy, 0, 1))).astype(
        np.float32
    )
