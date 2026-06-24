"""Chessboard recognition: board image -> 8x8 grid -> FEN.

Pipeline (classic computer vision, no machine learning / no training):

  1. SLICE   - resize the cropped board and cut it into 64 square images.
  2. LEARN   - from one known position (the starting position) learn:
                 * the empty-square background, separately for light & dark
                   squares (their colours differ);
                 * a "residual" template for each piece = piece cell minus the
                   empty background of its square colour. Subtracting the
                   background makes a piece look the same on light or dark
                   squares, so we only need to see each piece once.
  3. MATCH   - for each square: subtract the background of its colour, remove
               the average brightness (so a brighter/darker screenshot still
               matches), and pick the nearest piece template by sum-of-squared
               difference. Flat (low-contrast) residual => empty square.

Works very well on clean digital boards (website/app screenshots). Photos of
physical boards need extra steps (perspective correction + a trained model).
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .render import START_FEN, fen_to_grid

CELL = 64               # every square is normalised to CELL x CELL pixels
OCC_THRESHOLD = 8.0     # mean |residual| below this => the square is empty


def load_rgb(path: str) -> np.ndarray:
    """Load an image file as an H x W x 3 uint8 RGB array."""
    return np.asarray(Image.open(path).convert("RGB"))


def slice_board(rgb: np.ndarray, cell: int = CELL) -> np.ndarray:
    """Resize a cropped board to (8*cell) square and split into 64 cells.

    Returns a float32 array of shape (8, 8, cell, cell, 3).
    """
    board = cv2.resize(rgb, (cell * 8, cell * 8), interpolation=cv2.INTER_AREA)
    board = board.astype(np.float32)
    cells = np.empty((8, 8, cell, cell, 3), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            cells[r, c] = board[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
    return cells


def _is_light(r: int, c: int) -> bool:
    """Top-left square (a8 for white-at-bottom) is light."""
    return (r + c) % 2 == 0


def build_templates(start_rgb: np.ndarray, cell: int = CELL) -> dict:
    """Learn background + per-piece residual templates from a start position."""
    cells = slice_board(start_rgb, cell)
    start = fen_to_grid(START_FEN)

    # 1) average the empty-square backgrounds, one per square colour
    bg: dict[bool, list] = {True: [], False: []}
    for r in range(8):
        for c in range(8):
            if start[r][c] == ".":
                bg[_is_light(r, c)].append(cells[r, c])
    empty = {colour: np.mean(np.stack(samples), axis=0)
             for colour, samples in bg.items()}

    # 2) per-piece residual template = cell - empty background of its colour,
    #    then remove the mean so matching ignores overall brightness.
    samples: dict[str, list] = {}
    for r in range(8):
        for c in range(8):
            piece = start[r][c]
            if piece == ".":
                continue
            resid = cells[r, c] - empty[_is_light(r, c)]
            samples.setdefault(piece, []).append(resid)
    pieces = {}
    for piece, residuals in samples.items():
        tmpl = np.mean(np.stack(residuals), axis=0)
        pieces[piece] = tmpl - tmpl.mean()

    return {"empty": empty, "pieces": pieces, "cell": cell}


def _classify(cell_img: np.ndarray, light: bool, templates: dict) -> str:
    resid = cell_img - templates["empty"][light]
    resid = resid - resid.mean()                 # brightness-invariant
    if float(np.mean(np.abs(resid))) < OCC_THRESHOLD:
        return "."
    best, best_score = ".", None
    for piece, tmpl in templates["pieces"].items():
        diff = resid - tmpl
        score = float(np.mean(diff * diff))
        if best_score is None or score < best_score:
            best, best_score = piece, score
    return best


def recognize_grid(rgb: np.ndarray, templates: dict, flip: bool = False) -> list[list[str]]:
    """Recognise a cropped board image into an 8x8 grid of FEN characters.

    flip=True if the board is shown from Black's perspective.
    """
    cells = slice_board(rgb, templates["cell"])
    grid = [["." for _ in range(8)] for _ in range(8)]
    for r in range(8):
        for c in range(8):
            grid[r][c] = _classify(cells[r, c], _is_light(r, c), templates)
    if flip:
        grid = [row[::-1] for row in grid[::-1]]
    return grid
