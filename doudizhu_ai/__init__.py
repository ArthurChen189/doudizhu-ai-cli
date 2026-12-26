"""doudizhu_ai: Classic Dou Dizhu (欢乐斗地主) Test-Time Search AI Engine."""

from doudizhu_ai.cards import (
    FULL_DECK,
    classify_move,
    compute_unseen_cards,
    format_cards,
    format_compact,
    is_bomb_or_rocket,
    legal_actions,
    parse_cards,
)
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.state import (
    NEXT_POS,
    POSITIONS,
    PREV_POS,
    GameState,
    classic_terminal_score,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "FULL_DECK",
    "POSITIONS",
    "NEXT_POS",
    "PREV_POS",
    "GameState",
    "ModelRegistry",
    "parse_cards",
    "format_cards",
    "format_compact",
    "legal_actions",
    "classify_move",
    "is_bomb_or_rocket",
    "compute_unseen_cards",
    "classic_terminal_score",
]
