"""New-board (10 mm ChArUco diamonds, marktable.pdf) geometry and detector.

The legacy 11 mm board lives in ``reconstruction/marked_a4`` and is left untouched.
"""
from .board import BoardSpec, load_board_spec
from .detect import detect_board, draw_observation

__all__ = ['BoardSpec', 'load_board_spec', 'detect_board', 'draw_observation']
