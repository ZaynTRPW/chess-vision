"""Synthetic chessboard rendering + FEN/grid helpers.

This module gives us *labelled* board images so we can measure how accurately
the recognizer reads a board. The recognition pipeline itself (vision.py) works
the same way on real screenshots -- this is just a controllable test source.

Grid convention used everywhere in this project:
    grid[r][c]   r = 0 is the TOP row of the image, c = 0 is the LEFT column.
    For a normal (white-at-bottom) board that means r=0 -> rank 8, c=0 -> file a.
    Empty squares are the character '.'.
"""
from __future__ import annotations

import random

from PIL import Image, ImageDraw, ImageFont

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"

# Every piece is drawn with a solid Unicode glyph; white vs black is encoded by
# fill colour (just like a real digital board). Keyed by lowercase piece char.
_GLYPH = {
    "k": "♚", "q": "♛", "r": "♜",
    "b": "♝", "n": "♞", "p": "♟",
}

# Fonts on Windows that actually contain the chess glyphs above.
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\seguisym.ttf",   # Segoe UI Symbol
    r"C:\Windows\Fonts\SEGUISYM.TTF",
    r"C:\Windows\Fonts\ARIALUNI.TTF",
    r"C:\Windows\Fonts\DejaVuSans.ttf",
]

# Pieces that can be sprinkled randomly when generating test positions
# (kings are placed separately so every position has exactly one of each).
_RANDOM_PIECES = list("PNBRQ") + list("pnbrq")


def fen_to_grid(placement: str) -> list[list[str]]:
    """FEN placement field -> 8x8 grid of chars ('.' for empty)."""
    grid: list[list[str]] = []
    for rank in placement.split("/"):
        row: list[str] = []
        for ch in rank:
            if ch.isdigit():
                row.extend(["."] * int(ch))
            else:
                row.append(ch)
        if len(row) != 8:
            raise ValueError(f"bad FEN rank {rank!r} (got {len(row)} squares)")
        grid.append(row)
    if len(grid) != 8:
        raise ValueError(f"bad FEN placement {placement!r} (got {len(grid)} ranks)")
    return grid


def grid_to_fen(grid: list[list[str]]) -> str:
    """8x8 grid -> FEN placement field (the part before the first space)."""
    ranks = []
    for row in grid:
        out, empty = "", 0
        for cell in row:
            if cell == ".":
                empty += 1
            else:
                if empty:
                    out += str(empty)
                    empty = 0
                out += cell
        if empty:
            out += str(empty)
        ranks.append(out)
    return "/".join(ranks)


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    raise RuntimeError("No chess-capable font found. Tried:\n  " +
                       "\n  ".join(_FONT_CANDIDATES))


def render_board(grid, square_px: int = 64,
                 light=(240, 217, 181), dark=(181, 136, 99)) -> Image.Image:
    """Render an 8x8 grid to a PIL RGB image (white at the bottom)."""
    size = square_px * 8
    img = Image.new("RGB", (size, size), light)
    draw = ImageDraw.Draw(img)
    font = _load_font(int(square_px * 0.78))

    for r in range(8):
        for c in range(8):
            x0, y0 = c * square_px, r * square_px
            is_light = (r + c) % 2 == 0
            draw.rectangle([x0, y0, x0 + square_px, y0 + square_px],
                           fill=light if is_light else dark)

            piece = grid[r][c]
            if piece == ".":
                continue
            glyph = _GLYPH[piece.lower()]
            if piece.isupper():                      # white piece
                fill, stroke = (248, 248, 248), (25, 25, 25)
            else:                                    # black piece
                fill, stroke = (25, 25, 25), (210, 210, 210)

            bbox = draw.textbbox((0, 0), glyph, font=font, stroke_width=2)
            gw, gh = bbox[2] - bbox[0], bbox[3] - bbox[1]
            gx = x0 + (square_px - gw) / 2 - bbox[0]
            gy = y0 + (square_px - gh) / 2 - bbox[1]
            draw.text((gx, gy), glyph, font=font, fill=fill,
                      stroke_width=2, stroke_fill=stroke)
    return img


def random_grid(rng: random.Random, fill_prob: float = 0.30) -> list[list[str]]:
    """Random board for testing: one king per side + a sprinkle of pieces.

    Not necessarily a *legal* position -- it only needs valid piece characters
    so we can check the recognizer reads every square correctly.
    """
    grid = [["." for _ in range(8)] for _ in range(8)]
    squares = [(r, c) for r in range(8) for c in range(8)]
    rng.shuffle(squares)

    (kr, kc), (k2r, k2c) = squares[0], squares[1]
    grid[kr][kc] = "k"
    grid[k2r][k2c] = "K"
    for (r, c) in squares[2:]:
        if rng.random() < fill_prob:
            grid[r][c] = rng.choice(_RANDOM_PIECES)
    return grid
