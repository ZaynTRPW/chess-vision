"""Self-test: render random positions, recognise them, report accuracy.

This proves the pipeline reads boards correctly. Templates are learned from a
clean starting position; the test images get mild noise + a random brightness
shift so we are NOT just checking pixel-for-pixel equality.

Run:
    .venv\\Scripts\\python.exe selftest.py
"""
import random

import numpy as np

from chessvision import vision
from chessvision.render import (
    START_FEN, fen_to_grid, grid_to_fen, random_grid, render_board,
)


def add_noise(rgb: np.ndarray, rng: np.random.Generator,
              sigma: float = 4.0, bright: float = 10.0) -> np.ndarray:
    """Mild Gaussian noise + global brightness shift (real-world-ish)."""
    out = rgb.astype(np.float32)
    out += rng.normal(0.0, sigma, out.shape)
    out += rng.uniform(-bright, bright)
    return np.clip(out, 0, 255).astype(np.uint8)


def main(n: int = 200, seed: int = 0) -> None:
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)

    start_img = np.asarray(render_board(fen_to_grid(START_FEN)))
    templates = vision.build_templates(start_img)

    cell_ok = cell_total = 0
    board_ok = 0
    first_mismatch = None

    for _ in range(n):
        truth = random_grid(rng)
        img = add_noise(np.asarray(render_board(truth)), nrng)
        pred = vision.recognize_grid(img, templates)

        ok = sum(truth[r][c] == pred[r][c] for r in range(8) for c in range(8))
        cell_ok += ok
        cell_total += 64
        if ok == 64:
            board_ok += 1
        elif first_mismatch is None:
            first_mismatch = (truth, pred)

    print(f"positions tested : {n}")
    print(f"square accuracy  : {cell_ok}/{cell_total} = {100 * cell_ok / cell_total:.2f}%")
    print(f"perfect boards   : {board_ok}/{n} = {100 * board_ok / n:.2f}%")
    if first_mismatch:
        truth, pred = first_mismatch
        print("\nfirst imperfect board:")
        print("  truth:", grid_to_fen(truth))
        print("  pred :", grid_to_fen(pred))
    else:
        print("\nevery board recognised perfectly.")


if __name__ == "__main__":
    main()
