"""Generate the synthetic videos used for C++/Python parity checks.

Videos are written as uncompressed BGR AVI (fourcc 0), so the C++ build and
OpenCV-Python decode exactly the same pixels whatever their FFmpeg versions.

    python tools/cpp_reference/make_test_videos.py <output dir>
"""

import sys
from pathlib import Path

import cv2
import numpy as np

FPS = 30


def write(out: Path, name: str, frames: list[np.ndarray], fps: float = FPS) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(out / name), 0, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {name}")
    for frame in frames:
        writer.write(frame)
    writer.release()


def gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def grating(width, height, period, angle=0.0, phase=0.0, low=0, high=255, square=False):
    """Stripes with the given period in pixels; ``angle`` in degrees."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    t = np.deg2rad(angle)
    u = x * np.cos(t) + y * np.sin(t)
    wave = np.sin(2 * np.pi * u / period + phase)
    if square:
        wave = np.sign(wave)
    return gray(low + (high - low) * (wave + 1) / 2)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)

    # Binary stripes over part of the frame, with a gap and a short burst
    w, h = 320, 180
    g = np.zeros((h, w, 3), np.uint8)
    s = (w // 2) // 16
    for k in range(0, 16, 2):
        g[:, k * s:(k + 1) * s] = 255
    blank = np.zeros_like(g)
    write(out, "pat_binary_320.avi", [g] * 45 + [blank] * 20 + [g] * 4 + [blank] * 20 + [g] * 20)

    # Smooth (sinusoidal) gratings take the DFT peak path, not the binary one
    w, h = 640, 360
    write(out, "pat_sine_640.avi", [grating(w, h, 40)] * 45)
    write(out, "pat_sine_lowcontrast_640.avi", [grating(w, h, 40, low=90, high=160)] * 45)
    write(out, "pat_sine_fewstripes_640.avi", [grating(w, h, 200)] * 45)
    write(out, "pat_diagonal_640.avi", [grating(w, h, 30, angle=35)] * 45)
    noisy = [
        gray(grating(w, h, 24)[:, :, 0] + rng.normal(0, 12, (h, w))) for _ in range(45)
    ]
    write(out, "pat_sine_noise_640.avi", noisy)

    # Frames wider than 480 are downscaled to 70 %
    w, h = 1280, 720
    write(out, "pat_drift_1280.avi", [grating(w, h, 64, phase=i * 0.4) for i in range(60)])
    cells = ((np.indices((h, w)) // 60).sum(axis=0) % 2 * 255).astype(np.uint8)
    checker = cv2.GaussianBlur(gray(cells), (0, 0), 2)
    write(out, "pat_checker_1280.avi", [checker] * 45)

    # Concentric rings
    w, h = 640, 480
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(x - w / 2, y - h / 2)
    write(out, "pat_rings_640.avi", [gray(127.5 + 127.5 * np.sin(2 * np.pi * r / 36))] * 45)

    # White/yellow stripes on black: luminance merges them, the colour-channel
    # fallback separates them (saturation varies, so the frame is "colourful")
    w, h = 320, 180
    stripe = np.zeros((h, w, 3), np.uint8)
    for k in range(128 // 8):
        stripe[:, k * 8:(k + 1) * 8] = (0, 255, 255) if k % 2 else (255, 255, 255)
    write(out, "pat_color_320.avi", [stripe] * 45)
    # Fully saturated red/green stripes: saturation does not vary, no fallback
    w, h = 640, 360
    stripe = np.zeros((h, w, 3), np.uint8)
    for k in range(w // 32):
        stripe[:, k * 32:(k + 1) * 32] = (0, 0, 255) if k % 2 else (0, 150, 0)
    write(out, "pat_redgreen_640.avi", [stripe] * 45)

    # Stripes over the whole frame, and the same stripes with the right edge
    # black: upstream finds no stripes in the first one (UPSTREAM_ISSUES.md U-16)
    size = 300
    stripe = np.zeros((size, size, 3), np.uint8)
    for x in range(0, size, 24):
        stripe[:, x:x + 12] = 255
    write(out, "pat_fullframe_300.avi", [stripe] * 60)
    stripe = stripe.copy()
    stripe[:, size - 60:] = 0
    write(out, "pat_nearfull_300.avi", [stripe] * 60)

    # Content without a pattern: blurred noise and a gradient pan
    noise = [cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), (0, 0), 6)
             for _ in range(45)]
    write(out, "nopat_noise_640.avi", noise)
    ramp = np.tile(np.linspace(0, 255, w * 2, dtype=np.float32), (h, 1))
    write(out, "nopat_ramp_640.avi", [gray(ramp[:, i * 8:i * 8 + w]) for i in range(45)])

    # Flashes (luminance, red) and an extended failure
    w, h = 640, 360
    frames = []
    for i in range(FPS * 8):
        if i < 90:
            frames.append(np.full((h, w, 3), 255 if (i // 3) % 2 else 0, np.uint8))
        elif i < 180:
            f = np.zeros((h, w, 3), np.uint8)
            if (i // 4) % 2:
                f[:, : w // 2] = (0, 0, 200)
            frames.append(f)
        else:
            frames.append(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    write(out, "flash_640.avi", frames)
    write(out, "flash_extended_640.avi",
          [np.full((h, w, 3), 255 if (i // 7) % 2 else 20, np.uint8) for i in range(FPS * 12)])
    # Non-integer frame rate
    write(out, "flash_2997_640.avi", frames[:120], fps=30000 / 1001)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
