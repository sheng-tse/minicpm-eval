"""Compare the text the model wrote with the words it actually spoke."""

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import partial

import zhconv

_CHINESE_DIGITS = {c: i for i, c in enumerate("零一二三四五六七八九")} | {"两": 2, "〇": 0}
_CHINESE_UNITS = {"十": 10, "百": 100, "千": 1000}
_CHINESE_NUMBER = re.compile(f"[{''.join(_CHINESE_DIGITS)}{''.join(_CHINESE_UNITS)}]+")

_ENGLISH_SMALL = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen".split()
    )
}
_ENGLISH_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_ENGLISH_NUMBER = re.compile(
    rf"\b(?:({'|'.join(_ENGLISH_TENS)})(?:[- ]({'|'.join(list(_ENGLISH_SMALL)[1:10])}))?|({'|'.join(_ENGLISH_SMALL)}))\b"
)

_WORD = re.compile(r"\d+(?:\.\d+)?|[a-z]+(?:'[a-z]+)?|[㐀-鿿]")


@dataclass
class Match:
    spoken: float  # share of the written words that were heard, 0 to 1
    missing: list[str]  # written but not heard
    extra: list[str]  # heard but not written


def tidy(text: str) -> str:
    """Take out stray spaces. The model writes in pieces, so it can say "3 0%", "$3 . 2 5" or "twenty- two"."""
    text = re.sub(r"(?<=\d) (?=\d)|(?<=\w-) (?=\w)", "", text)
    return re.sub(r"(?<=\d) \. ?(?=\d)", ".", text)


def split_words(text: str) -> list[str]:
    """Split into words. A whole number or one Chinese character counts as one word.

    Number words become digits, because Whisper may write 二十二 or "twenty-two" as 22.
    """
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    text = zhconv.convert(text, "zh-cn")  # Whisper sometimes writes traditional characters
    text = re.sub(r"\bok\b", "okay", text)
    text = re.sub(r"(?<=[a-z]) '(?=(?:s|t|m|d|re|ll|ve)\b)", "'", text)  # the model sometimes writes "can 't"
    text = re.sub(r"\b(there|where|here|that|what|it)'s\b", r"\1 is", text)
    text = _CHINESE_NUMBER.sub(lambda m: f" {_chinese_to_int(m[0])} ", text)
    text = _ENGLISH_NUMBER.sub(_english_to_int, text)
    for unit in ("hundred", "thousand"):  # hundreds first, because thousands can contain them
        text = re.sub(rf"\b(\d{{1,3}}|a) {unit}\b(?:(?: and)? (\d{{1,3}})\b)?", partial(_multiply, unit), text)
    text = re.sub(r"(?<=\d)[:,](?=\d{2,3}\b)", "", text)
    return _WORD.findall(text)


def compare(written: str, heard: str) -> Match:
    a, b = split_words(written), split_words(heard)
    a, b = _join_compounds(a, b), _join_compounds(b, a)
    missing, extra, same = [], [], 0
    for tag, a0, a1, b0, b1 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            same += a1 - a0
        else:
            missing += a[a0:a1]
            extra += b[b0:b1]
    return Match(same / len(a) if a else 1.0, missing, extra)


def _join_compounds(words: list[str], other: list[str]) -> list[str]:
    """Join two neighboring words if the other side writes them as one, like "ride share" and "rideshare"."""
    single = set(other)
    joined = []
    for word in words:
        pair = joined[-1] + word if joined else ""
        if pair in single and pair.isascii() and pair.isalpha():
            joined[-1] = pair
        else:
            joined.append(word)
    return joined


def _chinese_to_int(word: str) -> str:
    if not any(c in _CHINESE_UNITS for c in word):
        return "".join(str(_CHINESE_DIGITS[c]) for c in word)  # read digit by digit, like a room number
    total, digit = 0, None
    for c in word:
        if c in _CHINESE_UNITS:
            total += (1 if digit is None else digit) * _CHINESE_UNITS[c]
            digit = None
        else:
            digit = _CHINESE_DIGITS[c]
    return str(total + (digit or 0))


def _english_to_int(match: re.Match) -> str:
    tens, ones, small = match.groups()
    if small:
        return str(_ENGLISH_SMALL[small])
    return str(_ENGLISH_TENS[tens] + (_ENGLISH_SMALL[ones] if ones else 0))


def _multiply(unit: str, match: re.Match) -> str:
    count, rest = match.groups()
    return str((1 if count == "a" else int(count)) * (100 if unit == "hundred" else 1000) + int(rest or 0))
