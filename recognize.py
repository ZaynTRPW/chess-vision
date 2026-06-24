"""Recognise a real (cropped) board screenshot and print its FEN.

Usage:
    .venv\\Scripts\\python.exe recognize.py --board board.png --ref startpos.png

    --board   a tight crop of the 8x8 board you want to read.
    --ref     a tight crop of the SAME board theme in the STARTING position,
              used to learn the piece templates. Just screenshot a new game
              once. If omitted, a built-in synthetic theme is used (demo only,
              will not match real piece graphics).
    --flip    the board is shown from Black's perspective.

Output is a FEN + an ASCII board + a Lichess analysis link, so you can study
the position. (This reads a static image you provide; it is not a live overlay.)
"""
import argparse

import chess
import numpy as np

from chessvision import vision
from chessvision.render import START_FEN, fen_to_grid, grid_to_fen, render_board


def main() -> None:
    ap = argparse.ArgumentParser(description="Read a chessboard image into a FEN.")
    ap.add_argument("--board", required=True, help="cropped board image to read")
    ap.add_argument("--ref", help="cropped start-position image of the same theme")
    ap.add_argument("--flip", action="store_true", help="board is from Black's side")
    args = ap.parse_args()

    if args.ref:
        ref = vision.load_rgb(args.ref)
    else:
        ref = np.asarray(render_board(fen_to_grid(START_FEN)))
    templates = vision.build_templates(ref)

    grid = vision.recognize_grid(vision.load_rgb(args.board), templates, flip=args.flip)
    placement = grid_to_fen(grid)
    fen = placement + " w - - 0 1"

    print("FEN placement :", placement)
    try:
        board = chess.Board(fen)
        print()
        print(board)
        print()
        print("full FEN      :", board.fen())
        print("Lichess study :", "https://lichess.org/analysis/" + fen.replace(" ", "_"))
    except ValueError as exc:
        print("(not a legal position as-is:", exc, ")")
        print("placement is still useful for debugging the recognizer.")


if __name__ == "__main__":
    main()
