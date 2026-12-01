"""Image changes used for the robustness tests: lighting, motion blur, noise.

All functions take and return RGB uint8 arrays of shape (H, W, 3). They use
only NumPy and OpenCV, so Dina can apply the exact same changes to the custom
CNN. Noise takes a seed so a run can be repeated.
"""

import cv2
import numpy as np


def change_brightness(img, factor):
    """Multiply pixel values.

    Below 1 is darker, above 1 is brighter.
    """
    out = img.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)


def motion_blur(img, kernel_size, angle=0.0):
    """Blur along a straight line, like a camera moving during the shot."""
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0
    center = (kernel_size / 2 - 0.5, kernel_size / 2 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (kernel_size, kernel_size))
    kernel /= kernel.sum()
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT)


def gaussian_noise(img, sigma, seed=0):
    """Add Gaussian noise.

    sigma is on the 0 to 255 scale.
    """
    rng = np.random.default_rng(seed)
    out = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


# Each condition is (family, label, function). The function takes (img, seed).
DEFAULT_CONDITIONS = [
    ("clean", "clean", lambda img, seed: img),
    ("lighting", "dark x0.3", lambda img, seed: change_brightness(img, 0.3)),
    ("lighting", "dark x0.6", lambda img, seed: change_brightness(img, 0.6)),
    ("lighting", "bright x1.5", lambda img, seed: change_brightness(img, 1.5)),
    ("lighting", "bright x2.0", lambda img, seed: change_brightness(img, 2.0)),
    ("motion blur", "kernel 5", lambda img, seed: motion_blur(img, 5, 0)),
    ("motion blur", "kernel 11", lambda img, seed: motion_blur(img, 11, 0)),
    ("motion blur", "kernel 21", lambda img, seed: motion_blur(img, 21, 0)),
    ("noise", "sigma 10", lambda img, seed: gaussian_noise(img, 10, seed)),
    ("noise", "sigma 25", lambda img, seed: gaussian_noise(img, 25, seed)),
    ("noise", "sigma 50", lambda img, seed: gaussian_noise(img, 50, seed)),
]
