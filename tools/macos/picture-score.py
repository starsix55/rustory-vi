#!/usr/bin/env python3
"""Picture score for one scene frame pair (M0): SSIM + mean absolute colour
error, optionally restricted to a skin-tone mask (the character mask proxy
used by the verdict hunts).

Usage:
  picture-score.py <frame.ppm|png> <reference.ppm|png> [--mask skin|all]

Both images are converted to float RGB in [0,1] at the reference size.
SSIM is the standard 11x11 Gaussian-windowed variant (Wang et al.),
computed per channel and averaged. Mean absolute error is per channel
in 0-255 units. With --mask skin, pixels are restricted to the skin-tone
proxy (same thresholds as hunt_face) in BOTH frames (union); the score
then describes the character area only.

Exit code 0 always (a score is a number, not a pass/fail); prints
"ssim=<v> mae=<v> mask=<n|all>".
"""
import sys

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def load(path, size):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize(size)).astype(np.float64) / 255.0


def _filter(x, w):
    # Separable convolution with reflect padding, kernel w (odd length).
    pad = len(w) // 2
    xp = np.pad(x, ((pad, pad), (pad, pad)), mode="reflect")
    tmp = np.zeros_like(x)
    for i, wi in enumerate(w):
        tmp += wi * xp[i:i + x.shape[0], pad:pad + x.shape[1]]
    tp = np.pad(tmp, ((0, 0), (pad, pad)), mode="reflect")
    out = np.zeros_like(x)
    for i, wi in enumerate(w):
        out += wi * tp[:, i:i + x.shape[1]]
    return out


def ssim(a, b):
    # 11x11 Gaussian kernel, sigma 1.5 (Wang et al.).
    ax = np.arange(11) - 5.0
    g = np.exp(-(ax ** 2) / (2 * 1.5 ** 2))
    g /= g.sum()
    w = np.outer(g, g)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    scores = []
    for ch in range(3):
        x, y = a[:, :, ch], b[:, :, ch]
        mx, my = _filter(x, g), _filter(y, g)
        vx = _filter(x * x, g) - mx * mx
        vy = _filter(y * y, g) - my * my
        cov = _filter(x * y, g) - mx * my
        s = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
        scores.append(float(s.mean()))
    return sum(scores) / len(scores)


def skin_mask(rgb):
    r, g, b = rgb[:, :, 0] * 255, rgb[:, :, 1] * 255, rgb[:, :, 2] * 255
    return (r > 90) & (g > 0.45 * r) & (g < 0.85 * r) & (b < 0.75 * r) & (r - b > 25)


def main(argv):
    args = argv[1:]
    if len(args) not in (2, 4) or (len(args) == 4 and (args[2] != "--mask" or args[3] not in ("skin", "all"))):
        print("usage: picture-score.py <frame> <reference> [--mask skin|all]", file=sys.stderr)
        return 2
    frame_path, ref_path = args[0], args[1]
    masked = len(args) == 4 and args[3] == "skin"
    with Image.open(ref_path) as im:
        size = im.size
    a = load(frame_path, size)
    b = load(ref_path, size)
    if masked:
        m = skin_mask(a) | skin_mask(b)
        n = int(m.sum())
        if n == 0:
            print("ssim=0.000000 mae=255.000 mask=0")
            return 0
        # SSIM on masked pixels only: approximate by scoring masked crops flattened
        # per channel with the same local statistics over the union mask.
        av, bv = a[m], b[m]
        mae = float(np.abs(av - bv).mean()) * 255.0
        # Global (non-windowed) SSIM form over the masked samples.
        score = 0.0
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        for ch in range(3):
            x, y = av[:, ch], bv[:, ch]
            mx, my = x.mean(), y.mean()
            vx, vy = x.var(), y.var()
            cov = ((x - mx) * (y - my)).mean()
            score += ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
        print(f"ssim={score / 3:.6f} mae={mae:.3f} mask={n}")
        return 0
    print(f"ssim={ssim(a, b):.6f} mae={float(np.abs(a - b).mean()) * 255.0:.3f} mask=all")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
