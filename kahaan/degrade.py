"""Make a clean page render look like a phone photo of a printed page.

Many policyholders only have a printed policy kit, so the realistic input is a
photo: the sheet lies on a table, the camera is a little tilted, the light is
uneven, the focus is soft, and WhatsApp recompresses the image.

Every step is seeded from (doc_id, page), so the same corpus always gives the
same photos. The parameters are moderate on purpose: a person can still read
every word, but a classic OCR engine starts to lose some.
"""
from __future__ import annotations

import hashlib

import numpy as np


def _rng(doc_id: str, page: int) -> np.random.Generator:
    seed = int(hashlib.sha256(f"{doc_id}:{page}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed)


def phone_photo(rgb: np.ndarray, doc_id: str, page: int, long_side: int = 1400, quality: int = 60):
    """Return (jpeg_bytes, params) for an RGB uint8 page image."""
    import cv2

    rng = _rng(doc_id, page)
    h, w = rgb.shape[:2]

    # 1. Put the sheet on a table: pad with a table colour.
    pad = int(0.07 * max(h, w))
    table = np.array([rng.integers(70, 110), rng.integers(60, 95), rng.integers(45, 80)], dtype=np.uint8)
    canvas = np.empty((h + 2 * pad, w + 2 * pad, 3), dtype=np.uint8)
    canvas[:] = table
    canvas[pad:pad + h, pad:pad + w] = rgb

    # 2. Tilted camera: move each corner of the sheet by up to 3.5% of the page size.
    H, W = canvas.shape[:2]
    src = np.float32([[pad, pad], [pad + w, pad], [pad + w, pad + h], [pad, pad + h]])
    jitter = rng.uniform(-0.035, 0.035, size=(4, 2)) * np.float32([w, h])
    dst = src + jitter.astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(canvas, M, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=table.tolist())

    # 3. Uneven light: a gradient across the page plus one soft shadow.
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(angle) * xx / W + np.sin(angle) * yy / H)
    grad = (grad - grad.min()) / (np.ptp(grad) + 1e-6)
    light = 0.78 + 0.27 * grad
    cx, cy = rng.uniform(0.1, 0.9) * W, rng.uniform(0.1, 0.9) * H
    sx, sy = rng.uniform(0.15, 0.35) * W, rng.uniform(0.15, 0.35) * H
    shadow = 1.0 - rng.uniform(0.12, 0.25) * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    lit = warped.astype(np.float32) * (light * shadow)[..., None]

    # 4. Soft focus and sensor noise.
    sigma = float(rng.uniform(0.6, 1.2))
    lit = cv2.GaussianBlur(lit, (0, 0), sigma)
    noise_sd = float(rng.uniform(2.0, 5.0))
    lit = lit + rng.normal(0, noise_sd, size=lit.shape).astype(np.float32)
    out = np.clip(lit, 0, 255).astype(np.uint8)

    # 5. Messaging-app size and compression.
    scale = long_side / max(out.shape[:2])
    if scale < 1:
        out = cv2.resize(out, (int(out.shape[1] * scale), int(out.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    params = {"corner_jitter_max": 0.035, "blur_sigma": round(sigma, 2), "noise_sd": round(noise_sd, 2),
              "long_side": long_side, "jpeg_quality": quality}
    return buf.tobytes(), params
