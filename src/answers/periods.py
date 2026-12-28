"""Turn "last quarter" or "Q2 FY27" into two dates. The end date is always excluded."""

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

MONTHS = {
    name: number
    for number, names in enumerate(
        (
            ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
            ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"),
            ("october", "oct"), ("november", "nov"), ("december", "dec"),
        ),
        1,
    )
    for name in names
}  # fmt: skip
_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
_YEAR = r"(20\d\d)"
_DASH = "-\u2013"
_FY_EXPR = (
    rf"fy\s*(?:((?:19|20)\d\d)(?:\s*[{_DASH}/]\s*(?:((?:19|20)\d\d)|(\d\d)))?"
    rf"|(\d\d)(?:\s*[{_DASH}/]\s*(\d\d))?)"
)
_SHARED_MONTH_RANGE = re.compile(
    rf"(?<![\w\-])(\d{{1,2}})(?:st|nd|rd|th)?(?:\s+(?:to|through|until|till)\s+|\s*[{_DASH}]\s*)"
    rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH})\s+{_YEAR}(?![\w\-])"
)
_SHARED_MONTH_BETWEEN = re.compile(
    rf"\bbetween\s+(?:the\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+and\s+"
    rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH})\s+{_YEAR}(?![\w\-])"
)
_DAY_DMY = re.compile(rf"(?<![\w\-])(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH})\s+{_YEAR}(?![\w\-])")
_DAY_MDY = re.compile(rf"(?<![\w\-])({_MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+{_YEAR}(?![\w\-])")
_DAY_ISO = re.compile(rf"(?<![\w\-]){_YEAR}-(\d\d)-(\d\d)(?![\w\-])")
_Q_FY = re.compile(rf"\bq([1-4])\s*(?:of\s*)?{_FY_EXPR}(?![\w\-])")
_H_FY = re.compile(rf"\b(first|second) half (?:of )?{_FY_EXPR}(?![\w\-])")
_Q_YEAR = re.compile(rf"\bq([1-4])\s*(?:of\s*)?{_YEAR}(?![\w\-])")
_H_YEAR = re.compile(rf"\b(first|second) half (?:of )?{_YEAR}(?![\w\-])")
_STANDALONE_FY = re.compile(rf"\b{_FY_EXPR}(?![\w\-])")
_MONTH_YEAR = re.compile(rf"(?<![\w\-])({_MONTH})\s+{_YEAR}(?![\w\-])")
_BARE_MONTH = re.compile(rf"\b(?:in|during|for|since)\s+({_MONTH})\b")
_YEAR_PREFIXED = re.compile(rf"\b(?:in|during|for|since|from|between)\s+{_YEAR}(?![\w\-])")
_YEAR_PAIR = re.compile(
    rf"(?<![\w\-]){_YEAR}\s+(?:and|vs\.?|versus|to|through|until|till|[{_DASH}])\s+{_YEAR}(?![\w\-])"
)
_TRAILING_CONJUNCTION_YEAR = re.compile(rf"\b(?:and|vs\.?|versus|or)\s+{_YEAR}(?![\w\-])")
_COMPARE_WORD = re.compile(r"\b(?:vs\.?|versus|compare|compared|comparing)\b")
_RANGE_CONNECTOR = re.compile(rf"^\s*(?:to|through|until|till|[{_DASH}])\s*$")
_AND_CONNECTOR = re.compile(r"^\s*and\s*$")
_BETWEEN_PREFIX = re.compile(r"\bbetween\s+(?:the\s+)?$")
_FROM_PREFIX = re.compile(r"\bfrom\s+(?:the\s+)?$")
_SINCE_PREFIX = re.compile(r"\bsince\s+(?:the\s+)?$")

# Words that change which days a date means. Without this check "before March 2026" would be read as March 2026.
_MONTH_WORDS = "|".join(sorted((name for name in MONTHS if name != "may"), key=len, reverse=True))
_QUALIFIER_BEFORE = re.compile(
    r"(?:\b(?:before|after|prior to|excluding|except(?: for)?|besides|other than|outside(?: of)?|apart from"
    r"|not (?:in|for|during|including)|but not|without)"
    r"|\b(?:early|mid|late)[\s\-]*(?:in)?"
    r"|\b(?:start|beginning|end|middle|rest|part) of"
    r"|\b(?:first|last|final) (?:(?:\d+|one|two|three|four|five|six|few) )?(?:days?|weeks?|months?|fortnight) of"
    r"|\b(?:week|day) \d+ of"
    r"|\b(?:weekends?|weekdays|(?:mon|tues|wednes|thurs|fri|satur|sun)days) (?:in|of|during)"
    r"|\bq[1-4](?: of)?|\b(?:first|second|third|fourth) (?:quarter|half)(?: of)?"
    rf"|\b(?:{_MONTH_WORDS})(?: of)?)"
    r"(?: the)?\s*$"
)
# "until" also joins the two ends of a range, so it only counts in front of the first date.
_UNTIL_BEFORE = re.compile(r"\b(?:until|till|up to|upto)(?: the)?\s*$")
_QUALIFIER_AFTER = re.compile(
    r"^\s*,?\s*(?:onwards?\b|(?:and|or) (?:earlier|later|before|after)\b"
    r"|(?:excluding|except|without|but not)(?: the)? (?:weekends?|weekdays|first|last|\d))"
)

# A word that says something about the date. One that no period has read means the period is not understood.
_DATE_WORD = re.compile(
    rf"\b(?:{_MONTH_WORDS}|q[1-4]|[1-4]q|h[12]|[12]h|(?:fy|cy)\d*|ytd|mtd|qtd|to date|fiscal|financial|calendar"
    r"|quarters?|half|halves|months?|weeks?|years?|days?|fortnight|today|yesterday|tomorrow"
    r"|same|previous|prior|next|past|compared|(?:19|20)\d\d)\b"
    r"|(?<!\w)['\u2019]\d\d\b"
    r"|\bmay\b(?!\s+(?:i|we|you|they|be|not|have)\b)"  # "may I" is a verb, not a month
)
# Words that can stand around a date word in a period that was not understood, as in "the last two weeks".
_DATE_COMPANIONS = frozenset(
    """last first this current recent coming ago to date few couple several one two three four five six seven eight
    nine ten eleven twelve""".split()  # noqa: SIM905
)
_MONTH_OF = re.compile(r"\bmonth of (?:the )?$")

Period = tuple[date, date]
_TokenKind = Literal["range", "day", "month_year", "period", "relative", "bare_month", "year"]


@dataclass(frozen=True)
class _Token:
    start_pos: int
    end_pos: int
    period: Period
    kind: _TokenKind


def _month_start(year: int, month: int) -> date:
    """Months outside 1 to 12 move into the neighbouring year."""
    return date(year + (month - 1) // 12, (month - 1) % 12 + 1, 1)


def _months(year: int, month: int, count: int) -> Period:
    return _month_start(year, month), _month_start(year, month + count)


def _mask(buffer: list[str], start: int, end: int) -> None:
    for i in range(start, end):
        buffer[i] = " "


def _fy_start_year(groups: tuple[str | None, ...]) -> int | None:
    """Return the calendar year in which the FY begins (1 April), matching Indian FY naming.

    FY26 and FY2026 both end on 31 March 2026 (start 2025).
    FY2026-27 and FY25-26 start on 1 April 2026 / 2025 and end on 31 March 2027 / 2026.
    """
    y1_full, y2_full, y2_short, y1_short, y2_short_pair = groups
    if y1_full:
        start_y = int(y1_full)
        if y2_full:
            end_y = int(y2_full)
            return start_y if end_y == start_y + 1 else None
        if y2_short:
            end_y = (start_y // 100) * 100 + int(y2_short)
            if end_y == start_y - 99:  # century rollover: FY1999-00 -> 2000, FY2099-00 -> 2100
                end_y += 100
            return start_y if end_y == start_y + 1 else None
        # Single FY year denotes the ending year (FY2027 -> April 2026..March 2027).
        return start_y - 1
    if y1_short:
        val = int(y1_short)
        if y2_short_pair:
            start_y = 2000 + val
            end_y = 2000 + int(y2_short_pair)
            return start_y if end_y == start_y + 1 else None
        return 1999 + val
    return None


def _relative_options(today: date) -> tuple[tuple[str, Period], ...]:
    quarter = (today.month - 1) // 3 * 3 + 1
    financial = today.year if today.month >= 4 else today.year - 1
    tomorrow = today + timedelta(days=1)
    monday = today - timedelta(days=today.weekday())
    return (
        (r"(last|previous) (financial|fiscal) year", _months(financial - 1, 4, 12)),
        (
            r"(this|current) (financial|fiscal) year|(financial|fiscal) year to date",
            (date(financial, 4, 1), tomorrow),
        ),
        (r"(last|previous) quarter", _months(today.year, quarter - 3, 3)),
        (r"(this|current) quarter|quarter to date", (_month_start(today.year, quarter), tomorrow)),
        (r"(last|previous) month", _months(today.year, today.month - 1, 1)),
        (r"(this|current) month|month to date", (_month_start(today.year, today.month), tomorrow)),
        (r"(last|previous) year", _months(today.year - 1, 1, 12)),
        (r"(this|current) year|year to date|so far this year", (date(today.year, 1, 1), tomorrow)),
        (r"(last|previous) week", (monday - timedelta(days=7), monday)),
        (r"yesterday", (today - timedelta(days=1), today)),
        (r"today", (today, tomorrow)),
    )


def _extract_tokens(text: str, today: date) -> list[_Token] | None:  # noqa: PLR0912, PLR0915
    buf = list(text)
    tokens: list[_Token] = []

    def cur() -> str:
        return "".join(buf)

    # 1. Shared-month day ranges (e.g. "1st to 15th April 2026", "between 1 and 15 April 2026").
    for shared_pattern in (_SHARED_MONTH_RANGE, _SHARED_MONTH_BETWEEN):
        for match in list(shared_pattern.finditer(cur())):
            try:
                first = date(int(match[4]), MONTHS[match[3]], int(match[1]))
                last = date(int(match[4]), MONTHS[match[3]], int(match[2]))
            except ValueError:
                return None
            if first > last:
                return None
            tokens.append(_Token(match.start(), match.end(), (first, last + timedelta(days=1)), "range"))
            _mask(buf, match.start(), match.end())

    # 2. Explicit day dates.
    for match in list(_DAY_DMY.finditer(cur())):
        try:
            day = date(int(match[3]), MONTHS[match[2]], int(match[1]))
        except ValueError:
            return None
        tokens.append(_Token(match.start(), match.end(), (day, day + timedelta(days=1)), "day"))
        _mask(buf, match.start(), match.end())
    for match in list(_DAY_MDY.finditer(cur())):
        try:
            day = date(int(match[3]), MONTHS[match[1]], int(match[2]))
        except ValueError:
            return None
        tokens.append(_Token(match.start(), match.end(), (day, day + timedelta(days=1)), "day"))
        _mask(buf, match.start(), match.end())
    for match in list(_DAY_ISO.finditer(cur())):
        try:
            day = date(int(match[1]), int(match[2]), int(match[3]))
        except ValueError:
            return None
        tokens.append(_Token(match.start(), match.end(), (day, day + timedelta(days=1)), "day"))
        _mask(buf, match.start(), match.end())

    # 3. Quarter, half-year, and FY expressions (most specific first).
    for match in list(_Q_FY.finditer(cur())):
        start_y = _fy_start_year(match.groups()[1:])
        if start_y is None:
            return None
        period = _months(start_y, 4 + 3 * (int(match[1]) - 1), 3)
        tokens.append(_Token(match.start(), match.end(), period, "period"))
        _mask(buf, match.start(), match.end())
    for match in list(_H_FY.finditer(cur())):
        start_y = _fy_start_year(match.groups()[1:])
        if start_y is None:
            return None
        month = 4 if match[1] == "first" else 10
        tokens.append(_Token(match.start(), match.end(), _months(start_y, month, 6), "period"))
        _mask(buf, match.start(), match.end())
    for match in list(_Q_YEAR.finditer(cur())):
        period = _months(int(match[2]), 3 * int(match[1]) - 2, 3)
        tokens.append(_Token(match.start(), match.end(), period, "period"))
        _mask(buf, match.start(), match.end())
    for match in list(_H_YEAR.finditer(cur())):
        month = 1 if match[1] == "first" else 7
        tokens.append(_Token(match.start(), match.end(), _months(int(match[2]), month, 6), "period"))
        _mask(buf, match.start(), match.end())
    for match in list(_STANDALONE_FY.finditer(cur())):
        start_y = _fy_start_year(match.groups())
        if start_y is None:
            return None
        tokens.append(_Token(match.start(), match.end(), _months(start_y, 4, 12), "period"))
        _mask(buf, match.start(), match.end())

    # 4. Month + year.
    for match in list(_MONTH_YEAR.finditer(cur())):
        period = _months(int(match[2]), MONTHS[match[1]], 1)
        tokens.append(_Token(match.start(), match.end(), period, "month_year"))
        _mask(buf, match.start(), match.end())

    # 5. Relative phrases (longest/most-specific patterns first).
    for pattern, period in _relative_options(today):
        for match in list(re.finditer(rf"\b(?:{pattern})\b", cur())):
            tokens.append(_Token(match.start(), match.end(), period, "relative"))
            _mask(buf, match.start(), match.end())

    # 6. Bare months preceded by a period preposition.
    for match in list(_BARE_MONTH.finditer(cur())):
        month = MONTHS[match[1]]
        year = today.year if month <= today.month else today.year - 1
        tokens.append(_Token(match.start(1), match.end(1), _months(year, month, 1), "bare_month"))
        _mask(buf, match.start(1), match.end(1))

    # 7. Years in an explicit year pair ("2025 and 2026") or with a period preposition.
    for match in list(_YEAR_PAIR.finditer(cur())):
        for group_idx in (1, 2):
            tokens.append(
                _Token(match.start(group_idx), match.end(group_idx), _months(int(match[group_idx]), 1, 12), "year")
            )
            _mask(buf, match.start(group_idx), match.end(group_idx))
    for match in list(_YEAR_PREFIXED.finditer(cur())):
        tokens.append(_Token(match.start(1), match.end(1), _months(int(match[1]), 1, 12), "year"))
        _mask(buf, match.start(1), match.end(1))
    for match in list(_TRAILING_CONJUNCTION_YEAR.finditer(cur())):
        tokens.append(_Token(match.start(1), match.end(1), _months(int(match[1]), 1, 12), "year"))
        _mask(buf, match.start(1), match.end(1))

    tokens.sort(key=lambda token: token.start_pos)
    return tokens


def _is_qualified(text: str, tokens: list[_Token]) -> bool:
    for index, token in enumerate(tokens):
        prefix = text[: token.start_pos]
        if _QUALIFIER_BEFORE.search(prefix) or (index == 0 and _UNTIL_BEFORE.search(prefix)):
            return True
        if _QUALIFIER_AFTER.match(text[token.end_pos :]):
            return True
    return False


def _outside(text: str, tokens: list[_Token]) -> str:
    """The text with every period blanked, and "month of" where it introduces one."""
    buf = list(text)
    for token in tokens:
        _mask(buf, token.start_pos, token.end_pos)
        if token.kind == "month_year" and (lead := _MONTH_OF.search(text[: token.start_pos])):
            _mask(buf, lead.start(), lead.end())
    return "".join(buf)


def _leaves_a_date_unread(text: str, tokens: list[_Token]) -> bool:
    """True if a date word, or with a period any number, is outside every period, as in "FY27 Q2"."""
    rest = _outside(text, tokens)
    return bool(_DATE_WORD.search(rest) or (tokens and re.search(r"\d", rest)))


def text_outside_period(question: str, today: date) -> str:
    """The question in lower case, without the words that name its period."""
    text = re.sub(r"\s+", " ", question.lower())
    return _outside(text, _extract_tokens(text, today) or [])


def names_a_period(question: str, today: date) -> bool:
    """True if some period was read, even one that is not the answer, or a date that does not exist."""
    text = re.sub(r"\s+", " ", question.lower())
    return _extract_tokens(text, today) != []


def is_date_word(word: str) -> bool:
    """True if every part of a word can belong to a period. "same" does not count: "on the same day" is a rule."""
    return all(
        part.isdigit() or part in _DATE_COMPANIONS or (part != "same" and _DATE_WORD.fullmatch(part) is not None)
        for part in word.split("-")
    )


def names_part_of_period(question: str, today: date) -> bool:
    """True for "before March 2026" or "FY27 Q2": a date is named, but it is not clear which days are meant."""
    text = re.sub(r"\s+", " ", question.lower())
    named = _extract_tokens(text, today) != [] or _DATE_WORD.search(text) is not None
    return named and parse_period(question, today) is None


def parse_period(question: str, today: date) -> Period | None:
    """The one period that a question names. None if there is no period, or if it is not clear which one."""
    text = re.sub(r"\s+", " ", question.lower())
    tokens = _extract_tokens(text, today)
    if not tokens or len(tokens) > 2 or _is_qualified(text, tokens) or _leaves_a_date_unread(text, tokens):
        return None

    tomorrow = today + timedelta(days=1)
    if len(tokens) == 1:
        token = tokens[0]
        # "from March 2026" may mean that month or everything since, so it is not guessed.
        if token.kind in ("day", "month_year", "bare_month") and _FROM_PREFIX.search(text[: token.start_pos]):
            return None
        if token.kind != "range" and _SINCE_PREFIX.search(text[: token.start_pos]):
            return (token.period[0], tomorrow) if token.period[0] <= today else None
        return token.period

    first, second = tokens
    if _COMPARE_WORD.search(text):
        return None
    range_kinds = {"day", "month_year"}
    if first.kind not in range_kinds or second.kind not in range_kinds:
        return None
    connector = text[first.end_pos : second.start_pos]
    is_range = bool(_RANGE_CONNECTOR.match(connector))
    if not is_range and _AND_CONNECTOR.match(connector):
        is_range = bool(_BETWEEN_PREFIX.search(text[: first.start_pos]))
    if not is_range:
        return None
    start, end = first.period[0], second.period[1]
    return (start, end) if first.period[0] <= second.period[0] and start < end else None
