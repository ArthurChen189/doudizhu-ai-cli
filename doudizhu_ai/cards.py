"""Classic Dou Dizhu card encoding, parsing, formatting, and exact 14-type move generation.

Card integer codes follow the standard DouZero / AlphaDou convention:
    3..10 -> 3..10
    J -> 11, Q -> 12, K -> 13, A -> 14, 2 -> 17
    BJ (Black/Small Joker, X) -> 20
    RJ (Red/Big Joker, D) -> 30
"""

from __future__ import annotations

import collections
import itertools
import re
from typing import Iterable, Mapping, Sequence

# Standard DouZero integer card codes in ascending order.
VALID_CARD_CODES: tuple[int, ...] = (
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 20, 30
)
VALID_CARD_SET: frozenset[int] = frozenset(VALID_CARD_CODES)

FULL_DECK: list[int] = sorted(
    [r for r in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17) for _ in range(4)]
    + [20, 30]
)
FULL_DECK_COUNTS: dict[int, int] = dict(collections.Counter(FULL_DECK))

CARD_TO_STR: dict[int, str] = {
    3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10",
    11: "J", 12: "Q", 13: "K", 14: "A", 17: "2", 20: "BJ", 30: "RJ",
}

CARD_TO_COMPACT: dict[int, str] = {
    3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "T",
    11: "J", 12: "Q", 13: "K", 14: "A", 17: "2", 20: "X", 30: "D",
}

_TOKEN_TO_CARD: dict[str, int] = {
    "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "10": 10, "T": 10,
    "J": 11, "Q": 12, "K": 13, "A": 14, "2": 17,
    "BJ": 20, "X": 20, "SJ": 20, "小王": 20,
    "RJ": 30, "D": 30, "LJ": 30, "大王": 30,
}

# Ordered longest-first for greedy compact string scanning.
_COMPACT_TOKENS: tuple[tuple[str, int], ...] = (
    ("10", 10),
    ("BJ", 20), ("RJ", 30), ("SJ", 20), ("LJ", 30),
    ("小王", 20), ("大王", 30),
    ("3", 3), ("4", 4), ("5", 5), ("6", 6), ("7", 7), ("8", 8), ("9", 9),
    ("T", 10), ("J", 11), ("Q", 12), ("K", 13), ("A", 14), ("2", 17),
    ("X", 20), ("D", 30),
)

# DouZero move type constants
MIN_SINGLE_CARDS = 5
MIN_PAIRS = 3
MIN_TRIPLES = 2

TYPE_0_PASS = 0
TYPE_1_SINGLE = 1
TYPE_2_PAIR = 2
TYPE_3_TRIPLE = 3
TYPE_4_BOMB = 4
TYPE_5_KING_BOMB = 5
TYPE_6_3_1 = 6
TYPE_7_3_2 = 7
TYPE_8_SERIAL_SINGLE = 8
TYPE_9_SERIAL_PAIR = 9
TYPE_10_SERIAL_TRIPLE = 10
TYPE_11_SERIAL_3_1 = 11
TYPE_12_SERIAL_3_2 = 12
TYPE_13_4_2 = 13
TYPE_14_4_22 = 14
TYPE_15_WRONG = 15

TYPE_ID_TO_NAME: dict[int, str] = {
    TYPE_0_PASS: "pass",
    TYPE_1_SINGLE: "single",
    TYPE_2_PAIR: "pair",
    TYPE_3_TRIPLE: "triple",
    TYPE_4_BOMB: "bomb",
    TYPE_5_KING_BOMB: "rocket",
    TYPE_6_3_1: "triple_single",
    TYPE_7_3_2: "triple_pair",
    TYPE_8_SERIAL_SINGLE: "straight",
    TYPE_9_SERIAL_PAIR: "pair_chain",
    TYPE_10_SERIAL_TRIPLE: "airplane",
    TYPE_11_SERIAL_3_1: "airplane_single",
    TYPE_12_SERIAL_3_2: "airplane_pair",
    TYPE_13_4_2: "four_two_singles",
    TYPE_14_4_22: "four_two_pairs",
    TYPE_15_WRONG: "invalid",
}


def _parse_compact_str(s: str) -> list[int]:
    """Parse a compact card string such as '34567', '10JQKA2BJRJ', or 'TJQKA2XD'."""
    upper = s.upper()
    out: list[int] = []
    i = 0
    n = len(upper)
    while i < n:
        matched = False
        for tok, code in _COMPACT_TOKENS:
            if upper.startswith(tok, i):
                out.append(code)
                i += len(tok)
                matched = True
                break
        if not matched:
            raise ValueError(f"Unrecognized card token at position {i} in {s!r}")
    return out


def parse_cards(spec: str | Sequence[str | int] | None) -> list[int]:
    """Parse card specifications into a sorted list of DouZero int codes.

    Accepts:
        - "" / "pass" / [] / None -> []
        - Compact strings: "34567", "TJQKA2XD", "10JQKA2BJRJ"
        - Delimited strings: "10 J Q K A 2 BJ RJ", "3,4,5,10,BJ"
        - Lists of strings/ints: ["3", "A", "BJ"], [14, 3, 20]
    """
    if spec is None:
        return []

    if isinstance(spec, str):
        text = spec.strip()
        if not text or text.lower() in ("pass", "none", "-"):
            return []
        if re.search(r"[\s,;]+", text):
            tokens = [t for t in re.split(r"[\s,;]+", text) if t]
            result: list[int] = []
            for tok in tokens:
                low = tok.lower()
                if low == "pass":
                    continue
                up = tok.upper()
                if up in _TOKEN_TO_CARD:
                    result.append(_TOKEN_TO_CARD[up])
                else:
                    result.extend(_parse_compact_str(tok))
            result.sort()
            return result
        result = _parse_compact_str(text)
        result.sort()
        return result

    if isinstance(spec, Iterable):
        result = []
        for item in spec:
            if isinstance(item, bool):
                raise ValueError(f"Invalid card value: {item!r}")
            if isinstance(item, int):
                if item not in VALID_CARD_SET:
                    raise ValueError(
                        f"Invalid DouZero card code: {item!r}. "
                        f"Valid codes are {VALID_CARD_CODES}"
                    )
                result.append(item)
            elif isinstance(item, str):
                tok = item.strip()
                if not tok or tok.lower() in ("pass", "none", "-"):
                    continue
                up = tok.upper()
                if up in _TOKEN_TO_CARD:
                    result.append(_TOKEN_TO_CARD[up])
                else:
                    result.extend(_parse_compact_str(tok))
            else:
                raise ValueError(f"Unsupported card entry type: {type(item).__name__}")
        result.sort()
        return result

    raise TypeError(f"Unsupported card spec type: {type(spec).__name__}")


def format_cards(cards: Sequence[int]) -> list[str]:
    """Format DouZero int codes into canonical string tokens ('3'..'10','J','Q','K','A','2','BJ','RJ')."""
    out: list[str] = []
    for c in cards:
        if c not in CARD_TO_STR:
            raise ValueError(f"Invalid DouZero card code: {c!r}")
        out.append(CARD_TO_STR[c])
    return out


def format_compact(cards: Sequence[int]) -> str:
    """Format DouZero int codes into compact notation (using T/X/D for 10/BJ/RJ)."""
    out: list[str] = []
    for c in cards:
        if c not in CARD_TO_COMPACT:
            raise ValueError(f"Invalid DouZero card code: {c!r}")
        out.append(CARD_TO_COMPACT[c])
    return "".join(out)


def is_bomb_or_rocket(cards: Sequence[int]) -> bool:
    """Return True if cards is a 4-of-a-kind bomb or the BJ+RJ rocket."""
    n = len(cards)
    if n == 4:
        return cards[0] == cards[1] == cards[2] == cards[3] and cards[0] < 20
    if n == 2:
        return (cards[0] == 20 and cards[1] == 30) or (cards[0] == 30 and cards[1] == 20)
    return False


def compute_unseen_cards(
    my_hand: Sequence[int],
    played_cards: Mapping[str, Sequence[int]],
) -> list[int]:
    """Return sorted remaining unseen cards across the other two players.

    Raises ValueError if my_hand + played_cards exceeds a standard 54-card deck.
    """
    counts = collections.Counter(FULL_DECK)
    for c in my_hand:
        if c not in VALID_CARD_SET:
            raise ValueError(f"Invalid card code in my_hand: {c!r}")
        counts[c] -= 1
        if counts[c] < 0:
            raise ValueError(f"Deck overflow for card {CARD_TO_STR[c]} ({c})")
    for pos, cards in played_cards.items():
        for c in cards:
            if c not in VALID_CARD_SET:
                raise ValueError(f"Invalid card code in played_cards[{pos!r}]: {c!r}")
            counts[c] -= 1
            if counts[c] < 0:
                raise ValueError(
                    f"Deck overflow for card {CARD_TO_STR[c]} ({c}) including played_cards[{pos!r}]"
                )
    unseen: list[int] = []
    for code in VALID_CARD_CODES:
        rem = counts[code]
        if rem > 0:
            unseen.extend([code] * rem)
    return unseen


# ---------------------------------------------------------------------------
# Exact DouZero / AlphaDou 14-type Move Detector, Generator, and Selector
# ---------------------------------------------------------------------------

def _is_continuous_seq(move: Sequence[int]) -> bool:
    for i in range(len(move) - 1):
        if move[i + 1] - move[i] != 1:
            return False
    return True


def _select(cards: Sequence[int], num: int) -> list[list[int]]:
    return [list(c) for c in itertools.combinations(cards, num)]


def get_move_type(move: Sequence[int]) -> dict[str, int]:
    """Exact DouZero/AlphaDou move detector returning {'type': ..., 'rank': ..., 'len': ...}."""
    m = sorted(move)
    move_size = len(m)
    move_dict = collections.Counter(m)

    if move_size == 0:
        return {"type": TYPE_0_PASS}

    if move_size == 1:
        return {"type": TYPE_1_SINGLE, "rank": m[0]}

    if move_size == 2:
        if m[0] == m[1]:
            return {"type": TYPE_2_PAIR, "rank": m[0]}
        if m == [20, 30]:
            return {"type": TYPE_5_KING_BOMB}
        return {"type": TYPE_15_WRONG}

    if move_size == 3:
        if len(move_dict) == 1:
            return {"type": TYPE_3_TRIPLE, "rank": m[0]}
        return {"type": TYPE_15_WRONG}

    if move_size == 4:
        if len(move_dict) == 1:
            return {"type": TYPE_4_BOMB, "rank": m[0]}
        if len(move_dict) == 2:
            if m[0] == m[1] == m[2] or m[1] == m[2] == m[3]:
                return {"type": TYPE_6_3_1, "rank": m[1]}
            return {"type": TYPE_15_WRONG}
        return {"type": TYPE_15_WRONG}

    if _is_continuous_seq(m):
        return {"type": TYPE_8_SERIAL_SINGLE, "rank": m[0], "len": len(m)}

    if move_size == 5:
        if len(move_dict) == 2:
            return {"type": TYPE_7_3_2, "rank": m[2]}
        return {"type": TYPE_15_WRONG}

    count_dict: dict[int, int] = collections.defaultdict(int)
    for _, n in move_dict.items():
        count_dict[n] += 1

    if move_size == 6:
        if (
            (len(move_dict) == 2 or len(move_dict) == 3)
            and count_dict.get(4) == 1
            and (count_dict.get(2) == 1 or count_dict.get(1) == 2)
        ):
            return {"type": TYPE_13_4_2, "rank": m[2]}

    if move_size == 8 and (
        (
            (len(move_dict) == 3 or len(move_dict) == 2)
            and (count_dict.get(4) == 1 and count_dict.get(2) == 2)
        )
        or count_dict.get(4) == 2
    ):
        return {
            "type": TYPE_14_4_22,
            "rank": max(c for c, n in move_dict.items() if n == 4),
        }

    mdkeys = sorted(move_dict.keys())
    if len(move_dict) == count_dict.get(2) and _is_continuous_seq(mdkeys):
        return {"type": TYPE_9_SERIAL_PAIR, "rank": mdkeys[0], "len": len(mdkeys)}

    if len(move_dict) == count_dict.get(3) and _is_continuous_seq(mdkeys):
        return {"type": TYPE_10_SERIAL_TRIPLE, "rank": mdkeys[0], "len": len(mdkeys)}

    # Check Type 11 (serial 3+1) and Type 12 (serial 3+2)
    if count_dict.get(3, 0) >= MIN_TRIPLES:
        serial_3: list[int] = []
        single: list[int] = []
        pair: list[int] = []

        for k, v in move_dict.items():
            if v == 3:
                serial_3.append(k)
            elif v == 1:
                single.append(k)
            elif v == 2:
                pair.append(k)
            else:
                return {"type": TYPE_15_WRONG}

        serial_3.sort()
        if _is_continuous_seq(serial_3):
            if len(serial_3) == len(single) + len(pair) * 2:
                return {
                    "type": TYPE_11_SERIAL_3_1,
                    "rank": serial_3[0],
                    "len": len(serial_3),
                }
            if len(serial_3) == len(pair) and len(move_dict) == len(serial_3) * 2:
                return {
                    "type": TYPE_12_SERIAL_3_2,
                    "rank": serial_3[0],
                    "len": len(serial_3),
                }

        if len(serial_3) == 4:
            if _is_continuous_seq(serial_3[1:]):
                return {
                    "type": TYPE_11_SERIAL_3_1,
                    "rank": serial_3[1],
                    "len": len(serial_3) - 1,
                }
            if _is_continuous_seq(serial_3[:-1]):
                return {
                    "type": TYPE_11_SERIAL_3_1,
                    "rank": serial_3[0],
                    "len": len(serial_3) - 1,
                }

    return {"type": TYPE_15_WRONG}


def classify_move(cards: Sequence[int]) -> tuple[str, int | None]:
    """Classify a move into (combo_type_name, primary_rank_or_None)."""
    info = get_move_type(cards)
    type_name = TYPE_ID_TO_NAME[info["type"]]
    return (type_name, info.get("rank"))


class MovesGener:
    """Exact port of DouZero/AlphaDou MovesGener."""

    def __init__(self, cards_list: Sequence[int]) -> None:
        self.cards_list: list[int] = sorted(cards_list)
        self.cards_dict: dict[int, int] = collections.defaultdict(int)
        for c in self.cards_list:
            self.cards_dict[c] += 1

        self.single_card_moves = self.gen_type_1_single()
        self.pair_moves = self.gen_type_2_pair()
        self.triple_cards_moves = self.gen_type_3_triple()
        self.bomb_moves = self.gen_type_4_bomb()
        self.final_bomb_moves = self.gen_type_5_king_bomb()

    def _gen_serial_moves(
        self,
        cards: Sequence[int],
        min_serial: int,
        repeat: int = 1,
        repeat_num: int = 0,
    ) -> list[list[int]]:
        if repeat_num < min_serial:
            repeat_num = 0

        single_cards = sorted(set(cards))
        seq_records: list[tuple[int, int]] = []
        moves: list[list[int]] = []

        start = i = 0
        longest = 1
        while i < len(single_cards):
            if i + 1 < len(single_cards) and single_cards[i + 1] - single_cards[i] == 1:
                longest += 1
                i += 1
            else:
                seq_records.append((start, longest))
                i += 1
                start = i
                longest = 1

        for seq_start, seq_longest in seq_records:
            if seq_longest < min_serial:
                continue
            longest_list = single_cards[seq_start : seq_start + seq_longest]

            if repeat_num == 0:
                steps = min_serial
                while steps <= seq_longest:
                    index = 0
                    while steps + index <= seq_longest:
                        target_moves = sorted(longest_list[index : index + steps] * repeat)
                        moves.append(target_moves)
                        index += 1
                    steps += 1
            else:
                if seq_longest < repeat_num:
                    continue
                index = 0
                while index + repeat_num <= seq_longest:
                    target_moves = sorted(longest_list[index : index + repeat_num] * repeat)
                    moves.append(target_moves)
                    index += 1

        return moves

    def gen_type_1_single(self) -> list[list[int]]:
        self.single_card_moves = [[c] for c in sorted(set(self.cards_list))]
        return self.single_card_moves

    def gen_type_2_pair(self) -> list[list[int]]:
        self.pair_moves = [[k, k] for k, v in self.cards_dict.items() if v >= 2]
        return self.pair_moves

    def gen_type_3_triple(self) -> list[list[int]]:
        self.triple_cards_moves = [[k, k, k] for k, v in self.cards_dict.items() if v >= 3]
        return self.triple_cards_moves

    def gen_type_4_bomb(self) -> list[list[int]]:
        self.bomb_moves = [[k, k, k, k] for k, v in self.cards_dict.items() if v == 4]
        return self.bomb_moves

    def gen_type_5_king_bomb(self) -> list[list[int]]:
        self.final_bomb_moves = []
        if 20 in self.cards_dict and 30 in self.cards_dict:
            self.final_bomb_moves.append([20, 30])
        return self.final_bomb_moves

    def gen_type_6_3_1(self) -> list[list[int]]:
        result: list[list[int]] = []
        for t in self.single_card_moves:
            for i in self.triple_cards_moves:
                if t[0] != i[0]:
                    result.append(t + i)
        return result

    def gen_type_7_3_2(self) -> list[list[int]]:
        result: list[list[int]] = []
        for t in self.pair_moves:
            for i in self.triple_cards_moves:
                if t[0] != i[0]:
                    result.append(t + i)
        return result

    def gen_type_8_serial_single(self, repeat_num: int = 0) -> list[list[int]]:
        return self._gen_serial_moves(
            self.cards_list, MIN_SINGLE_CARDS, repeat=1, repeat_num=repeat_num
        )

    def gen_type_9_serial_pair(self, repeat_num: int = 0) -> list[list[int]]:
        single_pairs = [k for k, v in self.cards_dict.items() if v >= 2]
        return self._gen_serial_moves(
            single_pairs, MIN_PAIRS, repeat=2, repeat_num=repeat_num
        )

    def gen_type_10_serial_triple(self, repeat_num: int = 0) -> list[list[int]]:
        single_triples = [k for k, v in self.cards_dict.items() if v >= 3]
        return self._gen_serial_moves(
            single_triples, MIN_TRIPLES, repeat=3, repeat_num=repeat_num
        )

    def gen_type_11_serial_3_1(self, repeat_num: int = 0) -> list[list[int]]:
        serial_3_moves = self.gen_type_10_serial_triple(repeat_num=repeat_num)
        serial_3_1_moves: list[list[int]] = []
        for s3 in serial_3_moves:
            s3_set = set(s3)
            new_cards = [c for c in self.cards_list if c not in s3_set]
            for sub in _select(new_cards, len(s3_set)):
                serial_3_1_moves.append(s3 + sub)
        return [k for k, _ in itertools.groupby(serial_3_1_moves)]

    def gen_type_12_serial_3_2(self, repeat_num: int = 0) -> list[list[int]]:
        serial_3_moves = self.gen_type_10_serial_triple(repeat_num=repeat_num)
        serial_3_2_moves: list[list[int]] = []
        pair_set = sorted(k for k, v in self.cards_dict.items() if v >= 2)
        for s3 in serial_3_moves:
            s3_set = set(s3)
            pair_candidates = [c for c in pair_set if c not in s3_set]
            for sub in _select(pair_candidates, len(s3_set)):
                serial_3_2_moves.append(sorted(s3 + sub * 2))
        return serial_3_2_moves

    def gen_type_13_4_2(self) -> list[list[int]]:
        four_cards = [k for k, v in self.cards_dict.items() if v == 4]
        result: list[list[int]] = []
        for fc in four_cards:
            cards_list = [k for k in self.cards_list if k != fc]
            for sub in _select(cards_list, 2):
                result.append([fc] * 4 + sub)
        return [k for k, _ in itertools.groupby(result)]

    def gen_type_14_4_22(self) -> list[list[int]]:
        four_cards = [k for k, v in self.cards_dict.items() if v == 4]
        result: list[list[int]] = []
        for fc in four_cards:
            cards_list = [k for k, v in self.cards_dict.items() if k != fc and v >= 2]
            for sub in _select(cards_list, 2):
                result.append([fc] * 4 + [sub[0], sub[0], sub[1], sub[1]])
        return result

    def gen_moves(self) -> list[list[int]]:
        moves: list[list[int]] = []
        moves.extend(self.gen_type_1_single())
        moves.extend(self.gen_type_2_pair())
        moves.extend(self.gen_type_3_triple())
        moves.extend(self.gen_type_4_bomb())
        moves.extend(self.gen_type_5_king_bomb())
        moves.extend(self.gen_type_6_3_1())
        moves.extend(self.gen_type_7_3_2())
        moves.extend(self.gen_type_8_serial_single())
        moves.extend(self.gen_type_9_serial_pair())
        moves.extend(self.gen_type_10_serial_triple())
        moves.extend(self.gen_type_11_serial_3_1())
        moves.extend(self.gen_type_12_serial_3_2())
        moves.extend(self.gen_type_13_4_2())
        moves.extend(self.gen_type_14_4_22())
        return moves


def _common_filter(moves: list[list[int]], rival_move: list[int]) -> list[list[int]]:
    r0 = rival_move[0]
    return [m for m in moves if m[0] > r0]


def _filter_3_1(moves: list[list[int]], rival_move: list[int]) -> list[list[int]]:
    rival_rank = rival_move[1]
    out: list[list[int]] = []
    for m in moves:
        m.sort()
        if m[1] > rival_rank:
            out.append(m)
    return out


def _filter_3_2(moves: list[list[int]], rival_move: list[int]) -> list[list[int]]:
    rival_rank = rival_move[2]
    out: list[list[int]] = []
    for m in moves:
        m.sort()
        if m[2] > rival_rank:
            out.append(m)
    return out


def _filter_serial_3(moves: list[list[int]], rival_move: list[int]) -> list[list[int]]:
    rival_counter = collections.Counter(rival_move)
    rival_rank = max(k for k, v in rival_counter.items() if v == 3)
    out: list[list[int]] = []
    for m in moves:
        mc = collections.Counter(m)
        my_rank = max(k for k, v in mc.items() if v == 3)
        if my_rank > rival_rank:
            out.append(m)
    return out


def _filter_4_2(moves: list[list[int]], rival_move: list[int]) -> list[list[int]]:
    rival_rank = rival_move[2]
    out: list[list[int]] = []
    for m in moves:
        m.sort()
        if m[2] > rival_rank:
            out.append(m)
    return out


def _filter_4_22(moves: list[list[int]], rival_move: list[int]) -> list[list[int]]:
    rival_counter = collections.Counter(rival_move)
    rival_rank = 0
    for k, v in rival_counter.items():
        if v == 4:
            rival_rank = k
    out: list[list[int]] = []
    for m in moves:
        mc = collections.Counter(m)
        my_rank = 0
        for k, v in mc.items():
            if v == 4:
                my_rank = k
        if my_rank > rival_rank:
            out.append(m)
    return out


def legal_actions(hand: Sequence[int], rival_move: Sequence[int]) -> list[list[int]]:
    """Generate all legal moves for `hand` against `rival_move` (empty = leading freely).

    Matches DouZero / AlphaDou's exact 14-type Classic Dou Dizhu move rules.
    Each returned move is sorted ascending and deduplicated.
    """
    sorted_hand = sorted(hand)
    sorted_rival = sorted(rival_move)
    mg = MovesGener(sorted_hand)

    rival_type_info = get_move_type(sorted_rival)
    rival_move_type = rival_type_info["type"]
    rival_move_len = rival_type_info.get("len", 1)

    if rival_move_type == TYPE_15_WRONG:
        raise ValueError(f"Invalid rival_move: {sorted_rival!r}")

    moves: list[list[int]] = []

    if rival_move_type == TYPE_0_PASS:
        moves = mg.gen_moves()
    elif rival_move_type == TYPE_1_SINGLE:
        moves = _common_filter(mg.gen_type_1_single(), sorted_rival)
    elif rival_move_type == TYPE_2_PAIR:
        moves = _common_filter(mg.gen_type_2_pair(), sorted_rival)
    elif rival_move_type == TYPE_3_TRIPLE:
        moves = _common_filter(mg.gen_type_3_triple(), sorted_rival)
    elif rival_move_type == TYPE_4_BOMB:
        all_moves = mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb()
        moves = _common_filter(all_moves, sorted_rival)
    elif rival_move_type == TYPE_5_KING_BOMB:
        moves = []
    elif rival_move_type == TYPE_6_3_1:
        moves = _filter_3_1(mg.gen_type_6_3_1(), sorted_rival)
    elif rival_move_type == TYPE_7_3_2:
        moves = _filter_3_2(mg.gen_type_7_3_2(), sorted_rival)
    elif rival_move_type == TYPE_8_SERIAL_SINGLE:
        moves = _common_filter(
            mg.gen_type_8_serial_single(repeat_num=rival_move_len), sorted_rival
        )
    elif rival_move_type == TYPE_9_SERIAL_PAIR:
        moves = _common_filter(
            mg.gen_type_9_serial_pair(repeat_num=rival_move_len), sorted_rival
        )
    elif rival_move_type == TYPE_10_SERIAL_TRIPLE:
        moves = _common_filter(
            mg.gen_type_10_serial_triple(repeat_num=rival_move_len), sorted_rival
        )
    elif rival_move_type == TYPE_11_SERIAL_3_1:
        moves = _filter_serial_3(
            mg.gen_type_11_serial_3_1(repeat_num=rival_move_len), sorted_rival
        )
    elif rival_move_type == TYPE_12_SERIAL_3_2:
        moves = _filter_serial_3(
            mg.gen_type_12_serial_3_2(repeat_num=rival_move_len), sorted_rival
        )
    elif rival_move_type == TYPE_13_4_2:
        moves = _filter_4_2(mg.gen_type_13_4_2(), sorted_rival)
    elif rival_move_type == TYPE_14_4_22:
        moves = _filter_4_22(mg.gen_type_14_4_22(), sorted_rival)

    if rival_move_type not in (TYPE_0_PASS, TYPE_4_BOMB, TYPE_5_KING_BOMB):
        moves = moves + mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb()

    if len(sorted_rival) != 0:
        moves = moves + [[]]

    # Sort each move ascending and deduplicate while preserving deterministic order.
    deduped: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for m in moves:
        m_sorted = sorted(m)
        key = tuple(m_sorted)
        if key not in seen:
            seen.add(key)
            deduped.append(m_sorted)

    return deduped
