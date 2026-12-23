"""Exact acceleration for the official LIBERO+ glass-blur pixel loop.

Keep upstream Gaussian filtering, pixel traversal and NumPy RNG semantics.
In particular, its tuple assignment aliases pixel views: the second assignment
reads the already updated first pixel. A conventional temporary-buffer swap
would change the benchmark, so the native loop preserves that behavior.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _shuffle_pixels(image, offsets, delta, iterations):
    index = 0
    for _ in range(iterations):
        for h in range(image.shape[0] - delta, delta, -1):
            for w in range(image.shape[1] - delta, delta, -1):
                dx, dy = offsets[index, 0], offsets[index, 1]
                index += 1
                for channel in range(image.shape[2]):
                    image[h, w, channel] = image[h + dy, w + dx, channel]
                    image[h + dy, w + dx, channel] = image[h, w, channel]


def install_exact_glass_blur():
    from libero.libero.envs import env_wrapper
    if getattr(env_wrapper.glass_blur, '_exact_acceleration', False):
        return
    original = env_wrapper.glass_blur
    gaussian = env_wrapper.gaussian

    def glass_blur(image, severity=1):
        if np.asarray(image).ndim != 3:
            return original(image, severity=severity)
        sigma, delta, iterations = (
            (0.5, 1, 3), (0.7, 1, 3), (0.9, 2, 3), (1.0, 2, 2),
            (1.1, 3, 2), (1.3, 3, 2), (1.5, 4, 2), (1.8, 4, 2),
            (2.2, 5, 1), (2.5, 5, 1),
        )[severity - 1]
        pixels = np.uint8(gaussian(np.array(image) / 255., sigma=sigma, channel_axis=-1) * 255)
        count = max(0, pixels.shape[0] - 2 * delta) * max(0, pixels.shape[1] - 2 * delta) * iterations
        offsets = np.random.randint(-delta, delta, size=(count, 2))
        _shuffle_pixels(pixels, offsets, delta, iterations)
        return np.clip(gaussian(pixels / 255., sigma=sigma, channel_axis=-1), 0, 1) * 255

    glass_blur._exact_acceleration = True
    env_wrapper.glass_blur = glass_blur
