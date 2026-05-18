"""Minimal end-to-end example.

Run:
    python examples/basic.py path/to/car.jpg "damage on car"
"""

from __future__ import annotations

import sys
import time

import numpy as np
from PIL import Image

import sam3_mac


def main():
    if len(sys.argv) < 3:
        print("usage: python examples/basic.py <image-path> <text-prompt>")
        sys.exit(2)

    image_path, prompt = sys.argv[1], sys.argv[2]

    device = sam3_mac.install(verbose=True)
    print(f"sam3-mac ready on device={device}")

    t0 = time.perf_counter()
    model, processor = sam3_mac.build_image_model(confidence_threshold=0.5)
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    pil = Image.open(image_path).convert("RGB")
    print(f"image: {pil.width}x{pil.height}")

    t1 = time.perf_counter()
    state = processor.set_image(pil)
    out = processor.set_text_prompt(prompt, state)
    print(f"inference in {time.perf_counter() - t1:.1f}s")

    boxes = out["boxes"].detach().cpu().float().numpy()
    scores = out["scores"].detach().cpu().float().numpy()
    masks = out["masks"].detach().cpu().bool().numpy() if out.get("masks") is not None else None

    print(f"\n{boxes.shape[0]} detection(s) for prompt={prompt!r}:")
    for i in range(boxes.shape[0]):
        x1, y1, x2, y2 = (int(round(v)) for v in boxes[i].tolist())
        m_info = "" if masks is None else f"  mask={masks[i].shape} ({int(masks[i].sum())} px)"
        print(f"  score={float(scores[i]):.3f}  bbox=[{x1}, {y1}, {x2}, {y2}]{m_info}")


if __name__ == "__main__":
    main()
