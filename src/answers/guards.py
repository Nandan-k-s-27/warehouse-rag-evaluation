"""Checks on the way in and on the way out."""

import re
import unicodedata
import urllib.parse
from collections.abc import Iterable, Iterator
from datetime import date
from typing import Any

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpArtifacts, NlpEngine
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    IbanRecognizer,
    InAadhaarRecognizer,
    InPanRecognizer,
    PhoneRecognizer,
)

# Mailboxes of teams, not of people.
PUBLIC_CONTACT = re.compile(r"^(support|help|hr|privacy|ethics|corporate)@marigold\.example$", re.I)
# A question never needs these, and it may be sent to a model.
IDENTITY_NUMBERS = frozenset({"IN_AADHAAR", "IN_PAN", "CREDIT_CARD", "IBAN_CODE"})
# Preserve joiners that carry meaning in Indic scripts and emoji sequences.
_MEANINGFUL_JOINERS = frozenset({"\u200c", "\u200d"})
_JSON_UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
_SPACED_PAN = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z](?:[\s.\-]*[A-Za-z]){4}[\s.\-]*\d(?:[\s.\-]*\d){3}[\s.\-]*[A-Za-z](?![A-Za-z0-9])"
)
_SPACED_CARD = re.compile(r"(?<!\d)\d(?:[\s.\-]*\d){12,18}(?!\d)")
_SPACED_AADHAAR = re.compile(r"(?<!\d)\d(?:[\s.\-]*\d){11}(?!\d)")
_AADHAAR_WINDOW = re.compile(r"(?<!\d)(?=(\d{4}[\s.\-]+\d{4}[\s.\-]+\d{4})(?!\d))")
_DIGIT_DOT = re.compile(r"(?<=\d)\.(?=\d)")
_SPACED_IBAN = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z][\s.\-]*[A-Za-z][\s.\-]*\d[\s.\-]*\d(?:[\s.\-]*[A-Za-z0-9]){11,30}(?![A-Za-z0-9])"
)
_SPLIT_PHONE = re.compile(r"(?<!\d)(?:\+\d{1,3}[\s.\-]+)?\d(?:[\s.\-]*\d){9,11}(?!\d)")
_SEPARATORS = re.compile(r"[\s.\-]+")
# Groups shaped like an identity or phone number, joined by one repeated punctuation mark. Kept apart from the
# separators above: there, any punctuation would join unrelated numbers. The lookahead finds overlapping groups.
_GROUPED_DIGITS = re.compile(r"(?<!\d)(?=(\d{4}\s*([^\w\s]|_)\s*\d{4}\s*\2\s*\d{4}(?:\s*\2\s*\d{4})?)(?!\d))")
# The same with different marks between the groups. Only used where the text speaks of a number.
_MIXED_DIGITS = re.compile(
    r"(?<!\d)(?=(\d{4}\s*(?:[^\w\s]|_)\s*\d{4}\s*(?:[^\w\s]|_)\s*\d{4}(?:\s*(?:[^\w\s]|_)\s*\d{4})?)(?!\d))"
)
# American Express cards are written as 4, 6 and 5 digits.
_GROUPED_AMEX = re.compile(r"(?<!\d)(3[47]\d\d)\s*([^\w\s]|_)\s*(\d{6})\s*\2\s*(\d{5})(?!\d)")
_GROUPED_PAN = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z]{3}[ABCFGHJLPTabcfghjlpt][A-Za-z])\s*([^\w\s]|_)\s*(\d{4})\s*\2\s*"
    r"([A-Za-z])(?![A-Za-z0-9])"
)
# A comma followed by a space separates a list of amounts, so it does not join a phone number.
_GROUPED_PHONE = re.compile(r"(?<!\d)([6-9]\d{4})(?:,|\s*[_(|]\s*)(\d{5})(?!\d)")
_YEARS = re.compile(r"(?:(?:19|20)\d\d)+")
# Lists of amounts are written like split numbers, so groups are joined only if the text speaks of a phone or an
# identity number, or if "_" joins them. Accepted trade-off: a number split by , / | or the like, with none of
# these words, is missed.
_NUMBER_CONTEXT = re.compile(
    r"\b(?:(?:call|phone|ph|tel|cell|mobile|mob|contact|whatsapp|number(?!\s+of\b)|aadhaar|aadhar|card|pan)\b"
    r"|no\.(?!\s*of\b))",
    re.I,
)
_LIST_PUNCTUATION = re.compile(r"\d[,;]\s")
# A four-digit group next to a date, which together can be an Aadhaar. A following date is not such a group.
_GROUP_AFTER = re.compile(r"[\s.\-]*\d{4}(?!\d|-\d)")
_GROUP_BEFORE = re.compile(r"(?<![\d-])\d{4}[\s.\-]*$")
_ISO_DATE = re.compile(r"(?<!\d)(?<!\d-)((?:19|20)\d\d)-(\d\d)-(\d\d)(?!-?\d)")
_NON_PHONE_PREFIX = re.compile(
    r"\b(?:order|invoice|timestamp|txn|transaction|reference|sku|receipt)"
    r"(?:\s*(?:no\.?|num(?:ber)?|id))?\s*[#:]?\s*$",
    re.I,
)
_DATE_HOUR_STAMP = re.compile(r"^(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?:[01]\d|2[0-3])$")
_BARE_TEN_DIGITS = re.compile(r"^\d{10}$")


# The recogniser in Presidio accepts public domain endings only, so it lets addresses on internal domains pass.
EMAIL = PatternRecognizer(
    supported_entity="EMAIL_ADDRESS",
    patterns=[Pattern("email", r"[\w.+%'-]+@[\w-]+(?:\.[\w-]+)+", 0.9)],
)


class InputRejected(Exception):
    """The question breaks a rule. The message is safe to show to the user."""


_MAX_WORDS_KEPT = 100_000


class _NoModelEngine(NlpEngine):
    """Presidio normally loads a language model to find names. Every check here is a pattern or a checksum."""

    def __init__(self) -> None:
        import spacy

        self._blank = spacy.blank
        self._nlp = self._blank("en")

    def load(self) -> None: ...

    def is_loaded(self) -> bool:
        return True

    def process_text(self, text: str, language: str) -> NlpArtifacts:
        # spaCy keeps every new word for ever, so a long-running server starts again now and then.
        if len(self._nlp.vocab.strings) > _MAX_WORDS_KEPT:
            self._nlp = self._blank("en")
        tokens = self._nlp(text)
        return NlpArtifacts(
            entities=[],
            tokens=tokens,
            tokens_indices=[token.idx for token in tokens],
            lemmas=[token.lower_ for token in tokens],
            nlp_engine=self,
            language=language,
        )

    def process_batch(
        self,
        texts: Iterable[str],
        language: str,
        batch_size: int = 1,  # noqa: ARG002
        n_process: int = 1,  # noqa: ARG002
        **_: Any,
    ) -> Iterator[tuple[str, NlpArtifacts]]:
        for text in texts:
            yield text, self.process_text(text, language)

    def is_stopword(self, word: str, language: str) -> bool:  # noqa: ARG002
        return bool(self._nlp.vocab[word].is_stop)

    def is_punct(self, word: str, language: str) -> bool:  # noqa: ARG002
        return bool(self._nlp.vocab[word].is_punct)

    def get_supported_entities(self) -> list[str]:
        return []

    def get_supported_languages(self) -> list[str]:
        return ["en"]


def _sanitize_utf8(text: str) -> str:
    """Replace lone UTF-16 surrogates so Presidio/spaCy never crash on UTF-8 encoding."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _strip_cf(text: str) -> str:
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


def _compact_aadhaar_and_dots(text: str) -> list[str]:
    """Run Aadhaar compaction, dot-to-space separation, and sliding 4-4-4 windows before card compaction."""

    def strip_sep(match: re.Match[str]) -> str:
        return _SEPARATORS.sub("", match.group(0))

    extra = [_SPACED_AADHAAR.sub(strip_sep, text), _DIGIT_DOT.sub(" ", text)]
    windows = [_SEPARATORS.sub("", match.group(1)) for match in _AADHAAR_WINDOW.finditer(text)]
    if len(windows) > 1:
        extra.append(" ".join(windows))
    return extra


def _compact_patterns(text: str) -> str:
    """Collapse separator characters inside obfuscated PAN, card, Aadhaar, IBAN, and phone spans."""

    def strip_sep(match: re.Match[str]) -> str:
        return _SEPARATORS.sub("", match.group(0))

    def space_sep(match: re.Match[str]) -> str:
        return _SEPARATORS.sub(" ", match.group(0))

    compacted = _SPACED_PAN.sub(strip_sep, text)
    compacted = _SPACED_CARD.sub(strip_sep, compacted)
    compacted = _SPACED_AADHAAR.sub(strip_sep, compacted)
    compacted = _SPACED_IBAN.sub(strip_sep, compacted)
    return _SPLIT_PHONE.sub(space_sep, compacted)


def _mask_iso_dates(text: str) -> str:
    """Hide real dates before compaction: the digits of two dates next to each other can pass as an Aadhaar."""

    def mask(match: re.Match[str]) -> str:
        before = match.string[max(0, match.start() - 8) : match.start()]
        if _GROUP_AFTER.match(match.string, match.end()) or _GROUP_BEFORE.search(before):
            return match.group(0)
        try:
            date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            return match.group(0)
        return " <> "

    return _ISO_DATE.sub(mask, text)


def _are_round_amounts(*groups: str) -> bool:
    """Amounts such as 3800 or 75000. A list of them can pass a checksum or look like a phone number."""
    return all(group.endswith("000" if len(group) == 5 else "00") for group in groups)


def _join_grouped(text: str) -> str:
    """Join the groups of numbers that are written with another separator, such as 4111_1111_1111_1111."""

    has_context = bool(_NUMBER_CONTEXT.search(text))

    def join_phone(match: re.Match[str]) -> str:
        first, second = match.group(1), match.group(2)
        wanted = has_context or "_" in match.group(0)
        return first + second if wanted and not _are_round_amounts(first, second) else match.group(0)

    joined = _GROUPED_PHONE.sub(join_phone, _GROUPED_PAN.sub(r"\1\3\4", text))
    joined = _GROUPED_AMEX.sub(r"\1\3\4", joined)
    numbers: list[str] = []
    matches = [m for m in _GROUPED_DIGITS.finditer(text) if has_context or m.group(2) == "_"]
    if has_context:
        matches += _MIXED_DIGITS.finditer(text)
    for match in matches:
        span = match.group(1)
        groups = re.findall(r"\d{4}", span)
        number = "".join(groups)
        # "3800, 8000, 4100" is a list, and so are years and round amounts with any separator.
        if not (_LIST_PUNCTUATION.search(span) or _YEARS.fullmatch(number) or _are_round_amounts(*groups)):
            numbers.append(number)
    return " ; ".join([joined, *numbers])


def _scan_variants(text: str) -> list[str]:
    sanitized = _sanitize_utf8(text)
    variants: list[str] = []
    seen: set[str] = set()

    def add(candidate: str) -> None:
        if candidate and candidate not in seen:
            seen.add(candidate)
            variants.append(candidate)

    add(sanitized)
    nfkc = unicodedata.normalize("NFKC", sanitized)
    no_cf = _strip_cf(nfkc)
    add(nfkc)
    add(no_cf)

    # Bounded fixed-point decode handles mixed/nested URL and JSON escapes (e.g. %\u0034\u0031, %2534).
    decoded = no_cf
    for _ in range(3):
        nxt = decoded
        if "%" in nxt:
            nxt = urllib.parse.unquote(nxt)
        if "\\u" in nxt:
            nxt = _JSON_UNICODE_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), nxt)
        nxt = _strip_cf(unicodedata.normalize("NFKC", _sanitize_utf8(nxt)))
        if nxt == decoded:
            break
        decoded = nxt
        add(decoded)

    for variant in list(variants):
        base = _mask_iso_dates(variant)
        add(_join_grouped(base))
        for pre_card in _compact_aadhaar_and_dots(base):
            add(pre_card)
        add(_compact_patterns(base))
    return variants


def _is_non_phone_context(text: str, start: int, end: int) -> bool:
    snippet = text[start:end]
    if not _BARE_TEN_DIGITS.match(snippet):
        return False
    if _DATE_HOUR_STAMP.match(snippet):
        return True
    prefix = text[max(0, start - 32) : start]
    return bool(_NON_PHONE_PREFIX.search(prefix))


class PersonalDataCheck:
    def __init__(self, threshold: float = 0.4) -> None:
        registry = RecognizerRegistry(supported_languages=["en"])
        for recognizer in (
            EMAIL,
            PhoneRecognizer(supported_regions=("IN",)),
            CreditCardRecognizer(),
            IbanRecognizer(),
            InAadhaarRecognizer(),
            InPanRecognizer(),
        ):
            registry.add_recognizer(recognizer)
        self._analyzer = AnalyzerEngine(registry=registry, nlp_engine=_NoModelEngine(), supported_languages=["en"])
        self._threshold = threshold

    def find(self, text: str) -> set[str]:
        """The kinds of personal data in a text. Never the data itself, so that the result can be logged."""
        if not text:
            return set()
        found: set[str] = set()
        for variant in _scan_variants(text):
            results = self._analyzer.analyze(variant, language="en", score_threshold=self._threshold)
            for result in results:
                snippet = variant[result.start : result.end]
                if result.entity_type == "EMAIL_ADDRESS" and PUBLIC_CONTACT.match(snippet):
                    continue
                if result.entity_type == "PHONE_NUMBER" and _is_non_phone_context(
                    variant, result.start, result.end
                ):
                    continue
                found.add(result.entity_type)
        return found


def clean_question(question: str, max_chars: int) -> str:
    """Remove control characters and extra spaces, and check the length."""
    cleaned_chars: list[str] = []
    for c in unicodedata.normalize("NFC", _sanitize_utf8(question)):
        if c in _MEANINGFUL_JOINERS:
            cleaned_chars.append(c)
        elif unicodedata.category(c) == "Cf":
            continue  # strip invisible format chars without splitting words
        elif unicodedata.category(c)[0] != "C":
            cleaned_chars.append(c)
        else:
            cleaned_chars.append(" ")
    text = re.sub(r"\s+", " ", "".join(cleaned_chars)).strip()
    if not re.sub(r"[\u200c\u200d]+", "", text).strip():
        raise InputRejected("Please type a question.")
    if len(text) > max_chars:
        raise InputRejected(f"Please keep the question under {max_chars} characters.")
    return text
