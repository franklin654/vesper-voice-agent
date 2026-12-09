"""Deterministic utterance normalisation for Tier-1 and Tier-2 routing.

Layer:
    Router / Preprocessing. Lowercases utterances, strips polite fillers and
    wake-phrase prefixes, normalises punctuation, and converts spoken English
    number words (`"twenty three"`, `"one hundred five"`) into digits.

Boundaries:
    - Pure string transformation; no I/O or locale-dependent side effects.

Feature flags:
    - None.

Concurrency:
    - Pure synchronous function called per utterance on the `asyncio` event
      loop.

Invariants:
    - Preserves characters needed by slots (`:`, `%`, `.`, `'`, `/`).

Failure modes:
    - None.

Side effects:
    - None.

References:
    - Phase 2 Guide v2.0.6 (§3.2).
"""

import re

_UNITS = {
    w: i
    for i, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ]
    )
}
_TENS = {
    w: 10 * i
    for i, w in enumerate(
        [
            "_",
            "_",
            "twenty",
            "thirty",
            "forty",
            "fifty",
            "sixty",
            "seventy",
            "eighty",
            "ninety",
        ]
    )
    if w != "_"
}
_FILLER = re.compile(
    r"^(?:(?:hey|ok|okay)\s+vesper\s+)?(?:(?:please|can you|could you|would you|will you)\s+)*"
)
_TAIL = re.compile(r"(?:\s+please)+$")
_NON_INTERNAL_DOT = re.compile(r"(?<!\w)\.|(?<=\w)\.(?!\w)")


def _numbers(tokens: list[str]) -> list[str]:
    """Runs of number words become digits: 'twenty three' -> '23', 'one hundred five' -> '105'."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in _UNITS or t in _TENS:
            total, cur, j = 0, 0, i
            while j < len(tokens):
                w = tokens[j]
                if w in _TENS and cur == 0:
                    cur = _TENS[w]
                elif w in _UNITS and (
                    cur == 0 or (cur % 10 == 0 and cur >= 20 and _UNITS[w] < 10)
                ):
                    cur += _UNITS[w]
                elif w == "hundred" and (cur or total == 0):
                    cur = (cur or 1) * 100
                    total, cur = total + cur, 0
                else:
                    break
                j += 1
            out.append(str(total + cur))
            i = j
        else:
            out.append(t)
            i += 1
    return out


def normalize(text: str) -> str:
    """Normalise `text` for routing: lowercase, strip fillers, and convert number words to digits."""
    t = text.lower().replace("-", " ")
    t = re.sub(r"[^\w\s:%.'/]", " ", t)
    t = _NON_INTERNAL_DOT.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = _FILLER.sub("", t)
    t = _TAIL.sub("", t)
    return " ".join(_numbers(t.split()))
