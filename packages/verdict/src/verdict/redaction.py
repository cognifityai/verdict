"""PII redaction. Modes: redact, hash. ("encrypt" is planned, not implemented —
rejected at init().)

Redaction uses built-in pattern matching, a linear ``@``-anchored email scanner,
Luhn card checks, and standard-library IP validation; it needs no extra
dependencies. A deeper
Presidio-based pass is a possible future addition but is NOT currently wired in.

Redaction is idempotent: ``redact(redact(x)) == redact(x)`` for every input
and mode. Storage adapters sanitize every record again before persistence and
conversation snapshots carry a digest of their redacted content, so a scan
whose output changes under re-application would either alter stored evidence
or reject the record. ``redact`` therefore returns a fixed point of the single
scan. For the variable-length digit patterns (phone, card, IPv6 candidates) a
placeholder is opaque: text beside it was classified by the scan that produced
it, so a placeholder edge does not let a greedy digit run re-partition itself
into one more match per scan. Every other pattern treats a placeholder edge
as the boundary it replaced, so a credential or address glued to a
placeholder is still removed.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import ipaddress
import json
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from verdict.evidence import AgentCaptureBatch, AgentEventType, AgentRunBundle
    from verdict.schema import Judgment, SpanRecord, Trace

RedactionMode = Literal["redact", "hash", "encrypt"]

_REDACTED = "<REDACTED>"
_MAX_NESTING_DEPTH = 64
_MAX_STRUCTURE_NODES = 10_000
_MAX_STRUCTURE_CHARACTERS = 1_000_000
_MAX_ERROR_BYTES = 10_000

# ``redact`` repeats the single scan until the text stops changing. Text
# without sensitive content costs one scan; text with a replacement costs one
# confirming scan more. Known mechanisms converge within three scans (see
# tests/test_redaction_idempotence.py); a text that is still changing at the
# cap fails closed instead of persisting a value that a later scan would
# change again.
_MAX_REDACTION_PASSES = 8
# Stands in for the placeholder when a candidate match touches a placeholder
# edge. Any ASCII word character works: the probe only asks whether the
# pattern still matches once the placeholder is treated as opaque content.
_PLACEHOLDER_EDGE_SENTINEL = "x"

# Longest textual IPv6 address:
# ``ffff:ffff:ffff:ffff:ffff:ffff:255.255.255.255``. Bounding each candidate
# side to this length keeps discovery linear even when an unrelated colon
# appears elsewhere in attacker-controlled text. Validation below remains the
# authority on whether the bounded candidate is actually an address.
_IPV6_MAX_TEXT_LEN = 45

# Provider message fields whose shape Verdict currently preserves in
# Trace.raw_messages. Values inside these fields are recursively sanitized.
# Unknown top-level fields are dropped rather than copied across the persistence
# boundary. Content blocks and tool payloads may themselves contain arbitrary
# JSON-compatible keys, all of which are preserved and sanitized recursively.
_MESSAGE_FIELDS = (
    "role",
    "content",
    "name",
    "tool_call_id",
    "tool_calls",
    "function_call",
    "metadata",
    "refusal",
    "audio",
    "cache_control",
)


# Cheap, fast first-pass patterns. This is NOT comprehensive PII detection — it
# covers the common, high-frequency accidental leaks in LLM traffic:
# provider/API credentials (including unlabeled vendor tokens with a
# distinctive prefix), email, URL, US SSN, payment-card-shaped digit runs,
# IPv4/IPv6, and US-style phone numbers. Known gaps (NOT handled — regex has no entity model):
# names, postal addresses, dates of birth, IBAN/passport numbers, separator-less
# phone numbers, and most non-US formats. Do not treat regex-only redaction as a
# compliance guarantee. A deeper entity-aware pass (e.g. Presidio) is a possible
# future addition but is NOT wired in today.
_HASHABLE_PLACEHOLDER_LABELS = (
    "SECRET|EMAIL|PROVIDER_KEY|GITHUB_TOKEN|BEARER_TOKEN|BASIC_AUTH|URL|"
    "SSN|CREDIT_CARD|IPV6|IP|PHONE"
)
_PLACEHOLDER_TEXT = (
    rf"(?:<REDACTED>|<(?:{_HASHABLE_PLACEHOLDER_LABELS})(?::[0-9a-f]{{12}})?>)"
)
_PLACEHOLDER = re.compile(_PLACEHOLDER_TEXT)
_REDACTION_TOKEN = re.compile(
    rf"(?P<placeholder>{_PLACEHOLDER_TEXT})|"
    r"(?P<assignment>"
    r"(?<![A-Za-z0-9_\\])"
    r"(?:[A-Za-z_]|\\+u[0-9A-Fa-f]{4})"
    r")",
    re.IGNORECASE,
)
_SENSITIVE_KEY_SUFFIXES = (
    "password",
    "passwd",
    "pwd",
    "passphrase",
    "authorization",
    "apikey",
    "accesstoken",
    "authtoken",
    "bearertoken",
    "refreshtoken",
    "sessiontoken",
    "identitytoken",
    "idtoken",
    "githubtoken",
    "token",
    "clientsecret",
    "privatekey",
    "secretaccesskey",
    "secretkey",
    "secret",
    "credential",
    "credentials",
    "cookie",
    "passcode",
)
_SENSITIVE_KEY_PLURAL_WORD_SUFFIXES = (
    ("passwords",),
    ("passwds",),
    ("pwds",),
    ("passphrases",),
    ("authorizations",),
    ("api", "keys"),
    ("api", "tokens"),
    ("access", "tokens"),
    ("auth", "tokens"),
    ("bearer", "tokens"),
    ("refresh", "tokens"),
    ("session", "tokens"),
    ("identity", "tokens"),
    ("id", "tokens"),
    ("github", "tokens"),
    ("client", "secrets"),
    ("private", "keys"),
    ("secret", "access", "keys"),
    ("secret", "keys"),
    ("secrets",),
    ("cookies",),
    ("passcodes",),
)
_SENSITIVE_KEY_PLURAL_EXACT_NAMES = frozenset(
    {"".join(words) for words in _SENSITIVE_KEY_PLURAL_WORD_SUFFIXES}
    | {
        # Unseparated scoped plural names have no recoverable word boundary.
        # Keep supported aliases exact instead of restoring collision-prone
        # plural suffix matching (for example, ``valid_tokens`` vs ``id_tokens``).
        "awssecretaccesskeys",
        "oidcidtokens",
        "useridtokens",
        "xapikeys",
        "xidtokens",
    }
)
_AGENT_SEMANTIC_CONTENT_FIELDS = {
    "instruction": frozenset({"text"}),
    "context": frozenset({"text", "value"}),
    "outcome": frozenset({"value"}),
}
_NON_SENSITIVE_TOKEN_FIELDS = frozenset(
    {
        "cachecreationinputtoken",
        "cachecreationinputtokens",
        "cachereadinputtoken",
        "cachereadinputtokens",
        "cachewriteinputtoken",
        "cachewriteinputtokens",
        "cachedinputtoken",
        "cachedinputtokens",
        "completiontoken",
        "completiontokens",
        "inputtoken",
        "inputtokens",
        "maxcompletiontoken",
        "maxcompletiontokens",
        "maxoutputtoken",
        "maxoutputtokens",
        "maxtoken",
        "maxtokens",
        "outputtoken",
        "outputtokens",
        "prompttoken",
        "prompttokens",
        "reasoningoutputtoken",
        "reasoningoutputtokens",
        "tokencount",
        "tokencounts",
        "totaltoken",
        "totaltokens",
    }
)
_JSON_UNICODE_KEY_ESCAPE = re.compile(r"\\u([0-9A-Fa-f]{4})", re.IGNORECASE)
_JSON_QUOTED_FRAGMENT = re.compile(r'"(?:\\.|[^"\\])*"')
_MAX_ENCODED_FRAGMENTS = 4096
_PEM_PRIVATE_KEY_BEGIN = re.compile(
    r"-----BEGIN (?P<label>(?:[A-Z0-9]+ )*PRIVATE KEY)-----"
)
_CREDENTIAL_URL = re.compile(
    r"(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]*://"
    r"[^\s:@/'\"]+:[^\s@/'\"]+@[^\s'\"]+"
)

# Vendor credentials whose documented prefix is distinctive enough to redact
# without a surrounding label. Each body has a minimum length so ordinary
# identifiers that share a prefix (``hf_hub_download``, ``npm_config_cache``)
# survive. Public identifiers such as Stripe ``pk_`` publishable keys are
# deliberately excluded.
_VENDOR_CREDENTIAL = (
    r"[rs]k_(?:live|test)_[A-Za-z0-9]{16,}"  # Stripe secret / restricted key
    r"|whsec_[A-Za-z0-9]{24,}"  # Stripe webhook signing secret
    r"|hf_[A-Za-z0-9]{30,}"  # Hugging Face
    r"|gl(?:pat|oas|dt|rt|cbt|ptt|ft|imt|soat|agent)-[A-Za-z0-9_-]{20,}"
    r"(?:\.[A-Za-z0-9_-]+)*"  # GitLab, including dotted routable tokens
    r"|(?:xox[abeoprs](?:\.xox[abeoprs])?|xapp)-[A-Za-z0-9-]{20,}"  # Slack
    r"|npm_[A-Za-z0-9]{36,}"  # npm
    r"|pypi-AgE[A-Za-z0-9_-]{40,}"  # PyPI / TestPyPI
    r"|gsk_[A-Za-z0-9]{40,}"  # Groq
    r"|xai-[A-Za-z0-9]{40,}"  # xAI
    r"|r8_[A-Za-z0-9]{30,}"  # Replicate
    r"|pplx-[A-Za-z0-9]{40,}"  # Perplexity
    r"|lsv2_(?:pt|sk)_[A-Za-z0-9_]{32,}"  # LangSmith
)

# A variable-length credential can absorb the first digits of a value glued
# directly to it. The boundary is unknowable, so redact the attached atom as
# one value rather than leaving an address or phone fragment after the token.
_CREDENTIAL_CONTINUATION = (
    r"(?P<lexical>[.:/%-][^\s<>\"'{}\[\],;]+)?"
    # Longest supported grouped card has 19 digits and 18 separators. Keep
    # the scan bounded, then validate complete candidates in the callback.
    r"(?P<numeric_tail> \d[0-9 -]{0,37})?"
)

_PATTERNS = {
    "PROVIDER_KEY": re.compile(
        r"(?<![A-Za-z])(?P<credential>sk-ant-[A-Za-z0-9_-]{16,}|"
        r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}|"
        rf"AKIA[A-Z0-9]{{16}}|AIza[A-Za-z0-9_-]{{30,}}|{_VENDOR_CREDENTIAL})"
        rf"{_CREDENTIAL_CONTINUATION}"
    ),
    "GITHUB_TOKEN": re.compile(
        r"(?<![A-Za-z])(?P<credential>gh[pousr]_[A-Za-z0-9]{20,}|"
        r"github_pat_[A-Za-z0-9_]{20,})"
        rf"{_CREDENTIAL_CONTINUATION}"
    ),
    "BEARER_TOKEN": re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    "BASIC_AUTH": re.compile(
        r"(?i)\b(?:proxy[-_ ]+)?authorization\s*:\s*Basic\s+"
        r"(?P<basic_credential>[A-Za-z0-9+/=]{8,})(?![A-Za-z0-9+/=])"
    ),
    # Email candidates are handled by the linear at-sign scanner below before
    # this mapping, so an email embedded in a URL is still classified as EMAIL.
    # More-specific numeric patterns run before greedier ones like PHONE.
    "URL": re.compile(r"https?://\S+"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    # CANDIDATE matcher only — a 13-19 digit run (optionally space/dash grouped)
    # is merely *card-shaped*. We do NOT redact on the regex alone. A complete
    # candidate or grouped prefix must pass Luhn and the valid-length gate;
    # an ambiguous grouped numeric identifier can still be removed.
    # The candidate ends on a digit so the placeholder never swallows the
    # separator after a card; the address or token that follows keeps its
    # boundary and is scanned normally.
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),
    # Candidate matcher only. Colons also occur in clocks and other structured
    # values and namespace separators. Match a whole token (including an IPv4
    # tail or scope ID) and validate it with ipaddress.IPv6Address below. The
    # word boundaries prevent a valid suffix such as ``d::`` from being carved
    # out of ``std::vector``. Both halves are bounded because the earlier
    # unbounded stars rescanned a long candidate-shaped run from every start
    # position whenever any unrelated colon existed later in the text.
    "IPV6": re.compile(
        r"(?<![0-9A-Za-z_])"
        rf"[0-9A-Fa-f:.]{{0,{_IPV6_MAX_TEXT_LEN}}}:"
        rf"[0-9A-Fa-f:.]{{0,{_IPV6_MAX_TEXT_LEN}}}"
        r"(?:%[0-9A-Za-z_.-]+)?"
        r"(?![0-9A-Za-z_])"
    ),
    "IP": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "PHONE": re.compile(r"(?:\+\d{1,3}[ -]?)?(?:\(\d{3}\)[ -]?|\d{3}[ -])\d{3}[ -]?\d{4}\b"),
}


def _safe_unicode(value: str) -> str:
    """Return valid Unicode scalars without PostgreSQL's forbidden NUL."""
    return (value.encode("utf-16-le", "surrogatepass")
            .decode("utf-16-le", "replace").replace("\x00", "\ufffd"))


def _decode_unicode_escapes(value: str) -> str | None:
    for _ in range(_MAX_NESTING_DEPTH):
        decoded = _JSON_UNICODE_KEY_ESCAPE.sub(
            lambda match: chr(int(match.group(1), 16)),
            value,
        )
        decoded = _safe_unicode(decoded)
        if decoded == value:
            return value
        value = decoded
    return None


def _redact_encoded_text(
    value: str, mode: RedactionMode, secret: str | None, depth: int,
) -> str:
    """Redact decoded text while retaining its nonsensitive content."""
    current = value
    wrappers = 0
    structured = False
    fragment_changed = False
    for _ in range(_MAX_NESTING_DEPTH):
        if current.lstrip().startswith(("{", "[")):
            try:
                parsed = json.loads(current)
            except (json.JSONDecodeError, RecursionError, ValueError):
                pass
            else:
                if isinstance(parsed, (dict, list)):
                    structured = True
                    break
        if current.lstrip().startswith('"'):
            try:
                unwrapped = json.loads(current)
            except (json.JSONDecodeError, RecursionError, ValueError):
                pass
            else:
                if isinstance(unwrapped, str) and unwrapped != current:
                    current = _safe_unicode(unwrapped)
                    wrappers += 1
                    continue
        if '"' in current and "\\" in current:
            pieces: list[str] = []
            cursor = 0
            fragments = 0
            changed = False
            for match in _JSON_QUOTED_FRAGMENT.finditer(current):
                pieces.append(current[cursor:match.start()])
                original = match.group(0)
                if "\\" not in original:
                    pieces.append(original)
                    cursor = match.end()
                    continue
                fragments += 1
                if fragments > _MAX_ENCODED_FRAGMENTS:
                    return _REDACTED
                try:
                    decoded_fragment = json.loads(original)
                except (json.JSONDecodeError, RecursionError, ValueError):
                    pieces.append(original)
                else:
                    sanitized_fragment = redact_structure(
                        decoded_fragment, mode=mode, secret=secret, _depth=depth + 1,
                    )
                    if not isinstance(sanitized_fragment, str):
                        return _REDACTED
                    if sanitized_fragment != decoded_fragment:
                        pieces.append(json.dumps(sanitized_fragment, ensure_ascii=False))
                        changed = True
                        fragment_changed = True
                    else:
                        pieces.append(original)
                cursor = match.end()
            if fragments:
                pieces.append(current[cursor:])
                assembled = "".join(pieces)
                if len(assembled) > _MAX_STRUCTURE_CHARACTERS:
                    return _REDACTED
                if changed:
                    current = assembled
                    continue
        if "\\\\u" in current:
            probe = current
            projection_changed = False
            for _ in range(_MAX_NESTING_DEPTH):
                collapsed = probe.replace("\\\\", "\\")
                decoded = _decode_unicode_escapes(collapsed)
                if decoded is None:
                    return _REDACTED
                before = redact(probe, mode, secret)
                after = redact(decoded, mode, secret)
                if Counter(_PLACEHOLDER.findall(after)) > Counter(_PLACEHOLDER.findall(before)):
                    current = after
                    fragment_changed = True
                    projection_changed = True
                    break
                if collapsed == probe:
                    break
                probe = collapsed
            else:
                return _REDACTED
            if projection_changed:
                continue
            break
        if _JSON_UNICODE_KEY_ESCAPE.search(current):
            decoded = _decode_unicode_escapes(current)
            if decoded is None:
                return _REDACTED
            if decoded != current:
                current = decoded
                continue
        break
    else:
        return _REDACTED
    sanitized = (redact_structure(current, mode=mode, secret=secret, _depth=depth + 1)
                 if structured else redact(current, mode, secret))
    if not isinstance(sanitized, str):
        return _REDACTED
    if (not fragment_changed and sanitized == current
            and redact(value, mode, secret) == value):
        return value
    for _ in range(wrappers):
        sanitized = json.dumps(sanitized, ensure_ascii=False)
    return sanitized


def _is_sensitive_key(key: str) -> bool:
    key = _decode_unicode_escapes(key)
    if key is None:
        return True
    normalized = "".join(re.findall(r"[A-Za-z0-9]+", key)).lower()
    if normalized in _NON_SENSITIVE_TOKEN_FIELDS:
        return False
    if any(normalized.endswith(suffix) for suffix in _SENSITIVE_KEY_SUFFIXES):
        return True
    separated = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", key)
    separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", separated)
    words = tuple(part.lower() for part in re.findall(r"[A-Za-z0-9]+", separated))
    return normalized in _SENSITIVE_KEY_PLURAL_EXACT_NAMES or any(
        words[-len(suffix) :] == suffix
        for suffix in _SENSITIVE_KEY_PLURAL_WORD_SUFFIXES
    )


def _secret_value(
    value: Any,
    mode: RedactionMode,
    secret: str | None,
) -> Any:
    if value is None:
        return None
    if isinstance(value, str) and (
        value == "<SECRET>" or re.fullmatch(r"<SECRET:[0-9a-f]{12}>", value)
    ):
        return value
    if mode == "hash" and isinstance(value, str):
        return _hash_match(value, "SECRET", secret)
    return "<SECRET>"


def _is_basic_auth_credential(value: str) -> bool:
    try:
        decoded = base64.b64decode(
            value + "=" * (-len(value) % 4),
            validate=True,
        )
    except (binascii.Error, ValueError):
        return False
    return b":" in decoded


def _preceding_backslashes(text: str, index: int) -> int:
    count = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        count += 1
        index -= 1
    return count


def _assignment_prefix(text: str, start: int) -> tuple[str | None, int, str | None]:
    cursor = start
    while cursor < len(text) and (
        text[cursor].isascii()
        and (text[cursor].isalnum() or text[cursor] in "_.-\\")
    ):
        cursor += 1
    key = text[start:cursor]
    if cursor < len(text) and text[cursor] in {"\"", "'"}:
        cursor += 1
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    if cursor >= len(text) or text[cursor] not in ":=":
        return None, cursor, None
    separator = text[cursor]
    cursor += 1
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    return key, cursor, separator


def _quoted_assignment_value(
    text: str,
    start: int,
    *,
    quote_prefix_length: int,
) -> tuple[int, int, int, str, str]:
    quote_index = start + quote_prefix_length
    quote = text[quote_index]
    content_start = quote_index + 1
    cursor = content_start
    while cursor < len(text):
        if text[cursor] != quote:
            cursor += 1
            continue
        backslashes = _preceding_backslashes(text, cursor)
        closes_value = (
            backslashes == quote_prefix_length
            if quote_prefix_length
            else backslashes % 2 == 0
        )
        if closes_value:
            closing_start = cursor - quote_prefix_length
            closing_end = cursor + 1
            quote_token = text[start:content_start]
            return (
                content_start,
                closing_start,
                closing_end,
                quote_token,
                text[closing_start:closing_end],
            )
        cursor += 1
    # A malformed unterminated value is sensitive through the line boundary.
    line_end = len(text)
    for delimiter in ("\r", "\n"):
        candidate = text.find(delimiter, content_start)
        if candidate >= 0:
            line_end = min(line_end, candidate)
    return content_start, line_end, line_end, "", ""


def _assignment_follows(text: str, start: int) -> bool:
    cursor = start
    quote_index = cursor
    while quote_index < len(text) and text[quote_index] == "\\":
        quote_index += 1
    if quote_index < len(text) and text[quote_index] in {"\"", "'"}:
        cursor = quote_index + 1
    match = _REDACTION_TOKEN.match(text, cursor)
    if match is None or match.group("assignment") is None:
        return False
    key, value_start, _ = _assignment_prefix(text, match.start())
    return (
        key is not None
        and value_start < len(text)
        and text[value_start] not in "=\r\n"
    )


def _unquoted_assignment_value_end(text: str, start: int) -> int:
    cursor = start
    while cursor < len(text):
        character = text[cursor]
        if character in "\r\n":
            return cursor
        if character.isspace():
            next_token = cursor
            while next_token < len(text) and text[next_token].isspace():
                if text[next_token] in "\r\n":
                    return cursor
                next_token += 1
            if _assignment_follows(text, next_token):
                return cursor
            cursor = next_token
            continue
        if character in ",;&":
            next_token = cursor + 1
            while next_token < len(text) and text[next_token].isspace():
                next_token += 1
            if _assignment_follows(text, next_token):
                return cursor
        if character in {"\"", "'"}:
            next_token = cursor + 1
            while next_token < len(text) and text[next_token].isspace():
                next_token += 1
            if next_token == len(text) or text[next_token] in ",}]":
                return cursor
        if character == "\\":
            quote_index = cursor
            while quote_index < len(text) and text[quote_index] == "\\":
                quote_index += 1
            if (
                quote_index < len(text)
                and text[quote_index] in {"\"", "'"}
                and (quote_index - cursor) % 2 == 1
            ):
                next_token = quote_index + 1
                while next_token < len(text) and text[next_token].isspace():
                    next_token += 1
                if next_token == len(text) or text[next_token] in ",}]":
                    return cursor
            cursor = quote_index
            continue
        cursor += 1
    return cursor


def _assignment_value_span(
    text: str,
    start: int,
) -> tuple[int, int, int, str, str] | None:
    if start >= len(text) or text[start] in "\r\n":
        return None
    quote_index = start
    while (
        quote_index < len(text)
        and text[quote_index] == "\\"
    ):
        quote_index += 1
    quote_prefix_length = quote_index - start
    if (
        quote_index < len(text)
        and text[quote_index] in {"\"", "'"}
        and (quote_prefix_length == 0 or quote_prefix_length % 2 == 1)
    ):
        return _quoted_assignment_value(
            text,
            start,
            quote_prefix_length=quote_prefix_length,
        )
    end = _unquoted_assignment_value_end(text, start)
    if end == start:
        return None
    return start, end, end, "", ""


def _redact_secret_assignments(
    text: str,
    mode: RedactionMode,
    secret: str | None,
) -> str:
    output: list[str] = []
    output_cursor = 0
    search_cursor = 0
    while True:
        match = _REDACTION_TOKEN.search(text, search_cursor)
        if match is None:
            break
        if match.group("placeholder") is not None:
            search_cursor = match.end()
            continue
        key, value_start, separator = _assignment_prefix(text, match.start())
        if key is None:
            search_cursor = max(match.end(), value_start)
            continue
        if not _is_sensitive_key(key):
            # Stop only at the prefix so assignments embedded in an ordinary
            # quoted field remain discoverable on the next search.
            search_cursor = value_start
            continue
        value_span = _assignment_value_span(text, value_start)
        if value_span is None:
            search_cursor = value_start
            continue
        content_start, content_end, value_end, opening, closing = value_span
        value = text[content_start:content_end]
        value_words = value.strip().split()
        authorization_scheme = value_words[0].lower() if len(value_words) == 2 else None
        is_authorization_scheme = (
            key.lower().replace("_", "").replace("-", "").endswith("authorization")
            and (
                authorization_scheme == "bearer"
                or (
                    authorization_scheme == "basic"
                    and _is_basic_auth_credential(value_words[1])
                )
            )
        )
        if (
            separator == ":"
            and not opening
            and any(character.isspace() for character in value.strip())
            and not is_authorization_scheme
        ):
            # An unquoted multiword colon clause is indistinguishable from
            # ordinary prose (for example, ``password: open Settings``).
            # Require either ``=`` or quotes for multiword assignment values.
            # Keep searching inside the clause for later unambiguous fields.
            search_cursor = value_start
            continue
        if _PLACEHOLDER.fullmatch(value) is not None:
            search_cursor = value_end
            continue
        replacement = (
            _hash_match(value, "SECRET", secret)
            if mode == "hash"
            else "<SECRET>"
        )
        output.append(text[output_cursor:value_start])
        output.append(f"{opening}{replacement}{closing}")
        output_cursor = value_end
        search_cursor = value_end
    if not output:
        return text
    output.append(text[output_cursor:])
    return "".join(output)


# Variable-length runs can re-partition next to their own placeholder family
# on a later scan. Other placeholder families remain ordinary boundaries so
# separately sensitive values glued together are both removed.
_DECIMAL_RUN_FAMILY = frozenset({"PHONE", "CREDIT_CARD"})
_OPAQUE_BESIDE: dict[str, frozenset[str]] = {
    "PHONE": _DECIMAL_RUN_FAMILY,
    "CREDIT_CARD": _DECIMAL_RUN_FAMILY,
    "IPV6": frozenset({"IPV6"}),
}
_NO_OPAQUE_EDGES: frozenset[str] = frozenset()


def _placeholder_label(placeholder: str) -> str:
    return placeholder[1:-1].split(":", 1)[0]


def _sub_outside_placeholders(
    text: str,
    pattern: re.Pattern[str],
    replacement: str | Callable[[re.Match[str]], str],
    *,
    opaque_beside: frozenset[str] = _NO_OPAQUE_EDGES,
) -> str:
    """Apply ``pattern`` to the text between placeholders.

    With ``opaque_beside`` a candidate that touches a matching placeholder edge is kept
    only if the pattern still matches the same span with a word character
    standing in for the placeholder; a rejected candidate is skipped whole,
    exactly as ``re.sub`` skips a candidate its callback declined. Without it,
    the placeholder edge is an ordinary boundary.
    """
    output: list[str] = []
    cursor = 0
    previous_opaque = False
    for placeholder in _PLACEHOLDER.finditer(text):
        this_opaque = _placeholder_label(placeholder.group(0)) in opaque_beside
        output.append(
            _scan_segment(
                text[cursor : placeholder.start()],
                pattern,
                replacement,
                after_placeholder=previous_opaque,
                before_placeholder=this_opaque,
            )
        )
        output.append(placeholder.group(0))
        cursor = placeholder.end()
        previous_opaque = this_opaque
    output.append(
        _scan_segment(
            text[cursor:],
            pattern,
            replacement,
            after_placeholder=previous_opaque,
            before_placeholder=False,
        )
    )
    return "".join(output)


def _scan_segment(
    segment: str,
    pattern: re.Pattern[str],
    replacement: str | Callable[[re.Match[str]], str],
    *,
    after_placeholder: bool,
    before_placeholder: bool,
) -> str:
    if not segment:
        return segment
    output: list[str] = []
    output_cursor = 0
    position = 0
    while True:
        match = pattern.search(segment, position)
        if match is None:
            break
        start, end = match.span()
        if end == start:
            position = start + 1
            continue
        touches_left = after_placeholder and start == 0
        touches_right = before_placeholder and end == len(segment)
        if (touches_left or touches_right) and not _survives_placeholder_edge(
            segment, pattern, match, touches_left, touches_right
        ):
            position = end
            continue
        output.append(segment[output_cursor:start])
        output.append(replacement if isinstance(replacement, str) else replacement(match))
        output_cursor = end
        position = end
    if not output:
        return segment
    output.append(segment[output_cursor:])
    return "".join(output)


def _survives_placeholder_edge(
    segment: str,
    pattern: re.Pattern[str],
    match: re.Match[str],
    touches_left: bool,
    touches_right: bool,
) -> bool:
    """Return whether the match still covers its span with the placeholder opaque.

    A probe match that runs past the original end only shows that the pattern
    has no assertion on that side, so the original span stands. A probe that
    fails, or backtracks to a shorter span, relied on the placeholder edge.
    """
    sentinel = _PLACEHOLDER_EDGE_SENTINEL
    probe = (sentinel if touches_left else "") + segment + (sentinel if touches_right else "")
    offset = 1 if touches_left else 0
    probe_match = pattern.match(probe, match.start() + offset)
    return probe_match is not None and probe_match.end() - offset >= match.end()


def _basic_auth_repl(
    match: re.Match[str],
    mode: RedactionMode,
    secret: str | None,
) -> str:
    if not _is_basic_auth_credential(match.group("basic_credential")):
        return match.group(0)
    if mode == "hash":
        return _hash_match(match.group(0), "BASIC_AUTH", secret)
    return "<BASIC_AUTH>"


def _is_word_character(character: str) -> bool:
    """Match the practical Unicode behavior of regex ``\\w`` per code point."""
    return character == "_" or character.isalnum()


def _is_email_local_character(character: str) -> bool:
    return _is_word_character(character) or character in ".+-"


def _is_email_domain_label_character(character: str) -> bool:
    return _is_word_character(character) or character == "-"


def _is_email_domain_tail_character(character: str) -> bool:
    return _is_email_domain_label_character(character) or character == "."


def _redact_emails(
    text: str,
    mode: RedactionMode,
    secret: str | None,
) -> str:
    """Redact email-shaped candidates in one monotonic scan.

    The previous search regex began with an unbounded local-part expression, so
    every possible start position rescanned a long token when the eventual
    candidate was malformed. Anchoring discovery on each ``@`` means every code
    point is visited a bounded number of times. Deliberately retain the previous
    permissive candidate grammar; validation breadth is unchanged here.
    """
    if "@" not in text:
        return text

    output: list[str] = []
    output_cursor = 0
    search_cursor = 0
    text_length = len(text)

    while True:
        at_index = text.find("@", search_cursor)
        if at_index < 0:
            break

        start = at_index
        while start > output_cursor and _is_email_local_character(text[start - 1]):
            start -= 1

        domain_end = at_index + 1
        while domain_end < text_length and _is_email_domain_label_character(text[domain_end]):
            domain_end += 1

        has_local = start < at_index
        has_domain_label = domain_end > at_index + 1
        has_dot = domain_end < text_length and text[domain_end] == "."
        tail_end = domain_end + 1
        if has_dot:
            while tail_end < text_length and _is_email_domain_tail_character(text[tail_end]):
                tail_end += 1
        has_domain_tail = has_dot and tail_end > domain_end + 1

        if not (has_local and has_domain_label and has_domain_tail):
            search_cursor = at_index + 1
            continue

        candidate = text[start:tail_end]
        output.append(text[output_cursor:start])
        output.append(_hash_match(candidate, "EMAIL", secret) if mode == "hash" else "<EMAIL>")
        output_cursor = tail_end
        search_cursor = tail_end

    if not output:
        return text
    output.append(text[output_cursor:])
    return "".join(output)


def redact(
    text: str | None,
    mode: RedactionMode = "redact",
    secret: str | None = None,
) -> str | None:
    """Redact PII from text.

    Args:
        text: The input string (or None).
        mode: "redact" → replace with placeholder; "hash" → HMAC-SHA-256 the value;
              "encrypt" → not yet implemented in v0.
        secret: HMAC secret (required for hash mode).

    Returns:
        Redacted string, or None if input was None. The result is a fixed
        point: redacting it again returns it unchanged. Text that is still
        changing after ``_MAX_REDACTION_PASSES`` scans fails closed to
        ``<REDACTED>``.
    """
    if text is None:
        return None
    if not isinstance(text, str):
        return _REDACTED
    if mode == "encrypt":
        raise NotImplementedError("encrypt mode is deferred to v0.5")
    if mode == "hash" and not secret:
        raise ValueError("hash mode requires a redaction_secret")

    current = _safe_unicode(text)
    for _ in range(_MAX_REDACTION_PASSES):
        following = _redact_once(current, mode, secret)
        if following == current:
            return current
        current = following
    return _REDACTED


def _redact_private_keys(text: str, mode: RedactionMode, secret: str | None) -> str:
    """Remove complete or truncated PEM private-key blocks in a linear scan."""
    output: list[str] = []
    cursor = 0
    while match := _PEM_PRIVATE_KEY_BEGIN.search(text, cursor):
        footer = f"-----END {match.group('label')}-----"
        footer_start = text.find(footer, match.end())
        end = len(text) if footer_start < 0 else footer_start + len(footer)
        output.append(text[cursor:match.start()])
        block = text[match.start():end]
        output.append(_hash_match(block, "SECRET", secret) if mode == "hash" else "<SECRET>")
        cursor = end
    if not output:
        return text
    output.append(text[cursor:])
    return "".join(output)


def _credential_repl(
    match: re.Match[str], label: str, mode: RedactionMode, secret: str | None,
) -> str:
    atom = match.group("credential") + (match.group("lexical") or "")
    tail = match.group("numeric_tail") or ""
    # AKIA has an exact 20-character width. Its trailing digits belong to the
    # key, not an inferred adjacent value; the ordinary scanners handle a
    # separate phone/card after the placeholder.
    if not tail or (atom.startswith("AKIA") and len(match.group("credential")) == 20):
        replacement = _hash_match(atom, label, secret) if mode == "hash" else f"<{label}>"
        return replacement + tail

    # A variable-width credential can swallow the first numeric group. Find
    # complete, validated values that extend into the bounded following tail.
    # Prefer a card over a phone and the longest validated card when shorter
    # prefixes also pass Luhn. Digit-ending credentials are intrinsically
    # ambiguous; prefer removing a valid sensitive shape.
    numeric = re.search(r"[0-9 -]{1,37}\Z", atom)
    prefix = numeric.group(0) if numeric else ""
    attached = prefix + tail
    consumed = 0
    for kind in ("CREDIT_CARD", "PHONE"):
        for end in range(len(prefix) + 1, len(attached) + 1):
            if not attached[end - 1].isdigit() or (end < len(attached) and attached[end].isdigit()):
                continue
            for start in range(end):
                if not attached[start].isdigit():
                    continue
                candidate = attached[start:end]
                if kind == "PHONE":
                    valid = bool(_PATTERNS[kind].fullmatch(candidate))
                else:
                    digits = candidate.replace(" ", "").replace("-", "")
                    valid = (bool(_PATTERNS[kind].fullmatch(candidate))
                             and len(digits) in _VALID_CARD_LENGTHS and _luhn_ok(digits))
                if valid:
                    consumed = end - len(prefix)
                    break
            if consumed and kind == "PHONE":
                break
        if consumed:
            break
    value = atom + tail[:consumed]
    replacement = _hash_match(value, label, secret) if mode == "hash" else f"<{label}>"
    return replacement + tail[consumed:]


def _redact_once(text: str, mode: RedactionMode, secret: str | None) -> str:
    """Run every scanner once, left to right, in fixed order."""
    out = _redact_private_keys(text, mode, secret)
    if "://" in out:
        out = _sub_outside_placeholders(
            out,
            _CREDENTIAL_URL,
            (lambda match: _hash_match(match.group(0), "URL", secret))
            if mode == "hash" else "<URL>",
        )
    # Email discovery is first for classification stability in URL contexts.
    out = _redact_emails(out, mode, secret)
    out = _redact_secret_assignments(out, mode, secret)
    for label, pat in _PATTERNS.items():
        if label in {"PROVIDER_KEY", "GITHUB_TOKEN"}:
            out = _sub_outside_placeholders(
                out, pat,
                lambda m, lbl=label: _credential_repl(m, lbl, mode, secret),
            )
        elif label == "CREDIT_CARD":
            # Validate whole candidates and complete grouped prefixes with Luhn.
            out = _sub_outside_placeholders(
                out,
                pat,
                lambda m, lbl=label: _credit_card_repl(m.group(0), lbl, mode, secret),
                opaque_beside=_OPAQUE_BESIDE[label],
            )
        elif label == "IPV6":
            # A colon is required by every IPv6 spelling.  Avoid entering the
            # candidate regex when one is absent: its permissive ``[0-9a-f:.]*``
            # prefix would otherwise rescan long digit/dot runs from every
            # position before proving that no candidate exists.
            if ":" not in out:
                continue
            out = _sub_outside_placeholders(
                out,
                pat,
                lambda m, lbl=label: _ipv6_repl(
                    m.group(0),
                    lbl,
                    mode,
                    secret,
                    following=m.string[m.end() : m.end() + 1],
                ),
                opaque_beside=_OPAQUE_BESIDE[label],
            )
        elif label == "BASIC_AUTH":
            out = _sub_outside_placeholders(
                out,
                pat,
                lambda match: _basic_auth_repl(match, mode, secret),
            )
        elif mode == "hash":
            out = _sub_outside_placeholders(
                out,
                pat,
                lambda m, lbl=label: _hash_match(m.group(0), lbl, secret),
                opaque_beside=_OPAQUE_BESIDE.get(label, _NO_OPAQUE_EDGES),
            )
        else:  # redact
            out = _sub_outside_placeholders(
                out, pat, f"<{label}>",
                opaque_beside=_OPAQUE_BESIDE.get(label, _NO_OPAQUE_EDGES),
            )
    return out


def sanitize_error_text(
    error: str | None,
    *,
    capture_content: bool,
    mode: RedactionMode = "redact",
    secret: str | None = None,
) -> str | None:
    """Sanitize captured exception evidence without changing control flow."""
    if error is None:
        return None
    if not isinstance(error, str):
        return _REDACTED
    if not capture_content:
        category, separator, _detail = error.partition(":")
        category = category.strip()
        if separator and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,127}", category):
            return category
        return "provider_error"
    sanitized = redact(error, mode=mode, secret=secret) or ""
    encoded = sanitized.encode("utf-8", errors="replace")
    return encoded[:_MAX_ERROR_BYTES].decode("utf-8", errors="ignore")


# Valid PAN lengths in circulation (digits only): 13 (older Visa), 14 (Diners),
# 15 (Amex), 16 (most), 19 (some Visa/Maestro). 17 and 18 are not assigned, so
# they're treated as non-cards even if they happen to pass Luhn.
_VALID_CARD_LENGTHS = frozenset({13, 14, 15, 16, 19})


def _luhn_ok(digits: str) -> bool:
    """Return True if `digits` (a string of decimal digits) passes the Luhn
    checksum. Empty/non-digit input returns False."""
    if not digits or not digits.isdigit():
        return False
    total = 0
    # Double every second digit counting from the rightmost.
    for i, ch in enumerate(reversed(digits)):
        n = ord(ch) - 48  # int(ch), faster/explicit
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _credit_card_repl(value: str, label: str, mode: RedactionMode, secret: str | None) -> str:
    """Replace a complete Luhn-valid card or a grouped prefix of a candidate.

    A later numeric group may be a status rather than part of the card. When
    a complete grouped prefix validates, privacy takes precedence over an
    ambiguous longer numeric identifier.
    """
    # The candidate regex greedily includes a later numeric status, which can
    # make a complete PAN fail Luhn. Only consider prefixes ending at a group
    # separator; never carve a card out of the middle of one digit group.
    for end in range(len(value), 0, -1):
        if not value[end - 1].isdigit() or (end < len(value) and value[end] not in " -"):
            continue
        candidate = value[:end]
        digits = candidate.replace(" ", "").replace("-", "")
        if len(digits) in _VALID_CARD_LENGTHS and _luhn_ok(digits):
            replacement = (_hash_match(candidate, label, secret) if mode == "hash"
                           else f"<{label}>")
            return replacement + value[end:]
    return value  # leave non-cards untouched


def _ipv6_repl(
    value: str,
    label: str,
    mode: RedactionMode,
    secret: str | None,
    *,
    following: str = "",
) -> str:
    """Replace the longest validated IPv6 prefix and preserve its suffix.

    Periods remain in the candidate grammar for mapped tails and scope IDs.
    Treat edge period runs as surrounding prose punctuation so sentence
    boundaries do not make the whole candidate fail open into cleartext. A
    trailing colon is also ambiguous: it can delimit an error message or bare
    port, but the permissive discovery pattern necessarily consumes it. Try
    only complete delimiter-separated prefixes, longest first, so an invalid
    suffix such as ``:54321`` is preserved whole rather than partially absorbed
    into an otherwise valid final hextet. A following ``::`` keeps hex-like
    C++/Rust namespace chains intact. Authoritative validation remains
    ``IPv6Address`` and the candidate's address portion is bounded by the regex.
    """
    leading_periods = len(value) - len(value.lstrip("."))
    address_end = len(value.rstrip("."))
    candidate = value[leading_periods:address_end]

    valid_end: int | None = None
    # The complete candidate is the common path. On failure, delimiter
    # positions are the only safe shortening points: trimming individual hex
    # characters from a five-digit port would leak the last digit while
    # misclassifying the first four as an IPv6 hextet.
    prefix_ends = [len(candidate)]
    bounded_base = candidate.split("%", 1)[0]
    prefix_ends.extend(
        index for index, character in enumerate(bounded_base) if index > 0 and character in ".:"
    )
    if len(bounded_base) < len(candidate):
        prefix_ends.append(len(bounded_base))

    for prefix_end in sorted(set(prefix_ends), reverse=True):
        # A second namespace separator after the proposed prefix is strong
        # evidence that this is a C++/Rust-style identifier chain rather than
        # an address followed by prose or a port. Without this guard,
        # ``dead::beef::codec`` is reduced to ``<IPV6>::codec`` because
        # ``dead::beef`` is independently valid IPv6 syntax.
        suffix_context = candidate[prefix_end:] + following
        if prefix_end < len(candidate) and suffix_context.startswith("::"):
            continue
        try:
            ipaddress.IPv6Address(candidate[:prefix_end])
        except ipaddress.AddressValueError:
            continue
        valid_end = prefix_end
        break

    if valid_end is None:
        return value

    address = candidate[:valid_end]
    prefix = value[:leading_periods]
    suffix = candidate[valid_end:] + value[address_end:]
    if mode == "hash":
        replacement = _hash_match(address, label, secret)
    else:
        replacement = f"<{label}>"
    return f"{prefix}{replacement}{suffix}"


def _hash_match(value: str, label: str, secret: str | None) -> str:
    assert secret is not None
    h = hmac.new(secret.encode("utf-8"), value.encode("utf-8"), hashlib.sha256)
    return f"<{label}:{h.hexdigest()[:12]}>"


def redact_messages(
    messages: object,
    mode: RedactionMode = "redact",
    secret: str | None = None,
) -> list[dict] | None:
    """Sanitize supported provider message shapes without mutating the input.

    Supported top-level fields are listed in ``_MESSAGE_FIELDS``. Their values
    may contain arbitrary JSON-compatible dict/list structures, including
    OpenAI tool-call arguments and Anthropic tool inputs/results. Every string
    key and value is redacted recursively. Unknown top-level fields are dropped;
    unsupported values, cycles, and excessive nesting fail closed.
    """
    if not isinstance(messages, list):
        return None
    out: list[dict] = []
    for message in messages:
        if not isinstance(message, dict):
            out.append({"role": "unknown", "content": _REDACTED})
            continue
        sanitized = {}
        for key in _MESSAGE_FIELDS:
            if key not in message:
                continue
            sanitized_key = redact(key, mode=mode, secret=secret) or key
            sanitized[sanitized_key] = redact_structure(message[key], mode=mode, secret=secret)
        out.append(sanitized)
    return out


def redact_structure(
    value: Any,
    mode: RedactionMode = "redact",
    secret: str | None = None,
    *,
    _depth: int = 0,
    _seen: set[int] | None = None,
    _memo: dict[tuple[int, int], tuple[Any, Any]] | None = None,
    _shared: set[int] | None = None,
    _max_nodes: int = _MAX_STRUCTURE_NODES,
    _max_characters: int = _MAX_STRUCTURE_CHARACTERS,
) -> Any:
    """Recursively redact a JSON-compatible value, failing closed otherwise.

    Provider payloads are expected to be JSON trees. Python-only shared or
    cyclic container graphs cannot be represented faithfully in JSON, so every
    multiply referenced non-root container fails closed. This prevents a tiny
    shared DAG from expanding exponentially at the later ``json.dumps`` storage
    boundary and guarantees that returned containers are never aliased.
    """
    if _shared is None:
        shared, within_budget = _analyze_structure(
            value,
            max_nodes=_max_nodes,
            max_characters=_max_characters,
        )
        if not within_budget:
            return _REDACTED
        # A directly supplied cyclic root remains representable as a container
        # whose back-edge is redacted. Shared descendants are redacted at every
        # occurrence, making the result independent of traversal order.
        if isinstance(value, (dict, list, tuple)):
            shared.discard(id(value))
        _shared = shared

    if _depth > _MAX_NESTING_DEPTH:
        return _REDACTED
    if isinstance(value, str):
        value = _safe_unicode(value)
        if value.lstrip().startswith(("{", "[")):
            duplicate_key = False

            def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                nonlocal duplicate_key
                result: dict[str, Any] = {}
                for key, child in pairs:
                    if key in result:
                        duplicate_key = True
                    result[key] = child
                return result

            try:
                parsed = json.loads(value, object_pairs_hook=object_pairs)
            except (json.JSONDecodeError, RecursionError, ValueError):
                pass
            else:
                if isinstance(parsed, (dict, list)):
                    sanitized = redact_structure(
                        parsed, mode=mode, secret=secret, _depth=_depth + 1,
                        _seen=_seen, _shared=None, _max_nodes=_max_nodes,
                        _max_characters=_max_characters,
                    )
                    if not isinstance(sanitized, (dict, list)):
                        return _REDACTED
                    if not duplicate_key and sanitized == parsed and redact(value, mode, secret) == value:
                        return value
                    return json.dumps(sanitized, separators=(",", ":"), ensure_ascii=False)
        if _JSON_UNICODE_KEY_ESCAPE.search(value) or value.lstrip().startswith('"'):
            return _redact_encoded_text(value, mode, secret, _depth)
        return redact(value, mode=mode, secret=secret)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return _REDACTED
        if isinstance(value, float):
            # A fractional metric is a numeric value, not a text digit run.
            # Inspect its whole-number component so a card supplied as a JSON
            # number still fails closed without corrupting latency/cost floats.
            whole = str(abs(math.trunc(value)))
            sanitized_whole = redact(whole, mode=mode, secret=secret)
            return value if sanitized_whole == whole else sanitized_whole
        try:
            rendered = str(value)
        except ValueError:
            return _REDACTED
        sanitized = redact(rendered, mode=mode, secret=secret)
        return value if sanitized == rendered else sanitized

    seen = _seen if _seen is not None else set()
    if isinstance(value, dict):
        identity = id(value)
        if identity in seen or identity in _shared:
            return _REDACTED
        seen.add(identity)
        try:
            entries: list[tuple[str, str, Any]] = []
            for key, child in value.items():
                if not isinstance(key, str):
                    return _REDACTED
                if _JSON_UNICODE_KEY_ESCAPE.search(key):
                    continue
                sanitized_key = redact(key, mode=mode, secret=secret) or _REDACTED
                if _is_sensitive_key(key):
                    entries.append(
                        (sanitized_key, key, _secret_value(child, mode, secret))
                    )
                    continue
                entries.append(
                    (
                        sanitized_key,
                        key,
                        redact_structure(
                            child,
                            mode=mode,
                            secret=secret,
                            _depth=_depth + 1,
                            _seen=seen,
                            _shared=_shared,
                            _max_nodes=_max_nodes,
                            _max_characters=_max_characters,
                        ),
                    )
                )
        finally:
            seen.remove(identity)
        return _mapping_from_redacted_entries(entries)

    if isinstance(value, (list, tuple)):
        identity = id(value)
        if identity in seen or identity in _shared:
            return _REDACTED
        seen.add(identity)
        try:
            result = [
                redact_structure(
                    child,
                    mode=mode,
                    secret=secret,
                    _depth=_depth + 1,
                    _seen=seen,
                    _shared=_shared,
                    _max_nodes=_max_nodes,
                    _max_characters=_max_characters,
                )
                for child in value
            ]
        finally:
            seen.remove(identity)
        return result
    return _REDACTED


def sanitize_agent_event_attributes(
    event_type: AgentEventType | str,
    attributes: dict[str, Any],
    mode: RedactionMode = "redact",
    secret: str | None = None,
) -> dict[str, Any]:
    """Sanitize one typed Agent event attribute mapping."""
    sanitized = redact_structure(attributes, mode=mode, secret=secret)
    if not isinstance(sanitized, dict):
        return {}
    event_kind = event_type if isinstance(event_type, str) else event_type.value
    paired_fields = _AGENT_SEMANTIC_CONTENT_FIELDS.get(event_kind, ())
    semantic_name = attributes.get("name")
    if isinstance(semantic_name, str) and _is_sensitive_key(semantic_name):
        for field in paired_fields:
            if field in sanitized:
                sanitized[field] = _secret_value(sanitized[field], mode, secret)
    return sanitized


def _analyze_structure(
    value: Any,
    *,
    max_nodes: int = _MAX_STRUCTURE_NODES,
    max_characters: int = _MAX_STRUCTURE_CHARACTERS,
) -> tuple[set[int], bool]:
    """Return multiply referenced container IDs and whether input is bounded."""
    references: Counter[int] = Counter()
    traversed: set[int] = set()
    nodes = 0
    characters = 0
    stack: list[tuple[Any, int]] = [(value, 0)]

    while stack:
        current, depth = stack.pop()
        nodes += 1
        if nodes > max_nodes:
            return set(), False
        if isinstance(current, str):
            characters += len(current)
            if characters > max_characters:
                return set(), False
            continue
        if depth > _MAX_NESTING_DEPTH or not isinstance(current, (dict, list, tuple)):
            continue

        identity = id(current)
        references[identity] += 1
        if identity in traversed:
            continue
        traversed.add(identity)

        if isinstance(current, dict):
            for key, child in current.items():
                if isinstance(key, str):
                    characters += len(key)
                    if characters > max_characters:
                        return set(), False
                stack.append((child, depth + 1))
        else:
            stack.extend((child, depth + 1) for child in current)

    return {identity for identity, count in references.items() if count > 1}, True


def _mapping_from_redacted_entries(
    entries: list[tuple[str, str, Any]],
) -> dict[str, Any]:
    """Build a deterministic mapping without dropping colliding redacted keys.

    Collision suffixes are assigned in ``(sanitized, original)`` order, but the
    mapping is emitted in final-key order so that sanitizing the result again
    (where ``<EMAIL>#10`` sorts before ``<EMAIL>#2``) yields the same
    serialization.
    """
    counts = Counter(sanitized for sanitized, _original, _value in entries)
    result: dict[str, Any] = {}
    used: set[str] = set()

    for sanitized, _original, child in sorted(entries, key=lambda item: (item[0], item[1])):
        candidate = sanitized
        if counts[sanitized] > 1 or candidate in used:
            suffix = 1
            candidate = f"{sanitized}#{suffix}"
            while candidate in used:
                suffix += 1
                candidate = f"{sanitized}#{suffix}"
        used.add(candidate)
        result[candidate] = child
    return dict(sorted(result.items()))


def sanitize_trace(
    trace: Trace,
    mode: RedactionMode = "redact",
    secret: str | None = None,
) -> Trace:
    """Apply the content privacy boundary to every content-bearing Trace field.

    Instrumentors call this with the configured mode before persistence. Storage
    adapters call it again in default redact mode so manually constructed traces
    cannot bypass the boundary. Redaction placeholders and hashes are idempotent.
    """
    trace.prompt_redacted = redact_structure(trace.prompt_redacted, mode=mode, secret=secret)
    trace.response_redacted = redact_structure(trace.response_redacted, mode=mode, secret=secret)
    trace.error = redact_structure(trace.error, mode=mode, secret=secret)
    for field_name in ("service_name", "environment"):
        value = getattr(trace, field_name, "")
        try:
            valid = isinstance(value, str) and len(value.encode("utf-8")) <= 256
        except UnicodeEncodeError:
            valid = False
        setattr(
            trace,
            field_name,
            (redact_structure(value, mode=mode, secret=secret) or "") if valid else "",
        )
    if trace.raw_messages is not None:
        trace.raw_messages = redact_messages(trace.raw_messages, mode=mode, secret=secret)
    sanitized_tags = redact_structure(trace.tags, mode=mode, secret=secret)
    # Keep the marker rather than silently dropping to {}: an over-budget or
    # unrepresentable structure must be visible, not indistinguishable from
    # "this trace had no tags".
    if not isinstance(sanitized_tags, dict):
        fallback = {"verdict.redaction_status": str(sanitized_tags)}
        if isinstance(trace.tags, dict):
            from verdict.trace_facts import bounded_response_markers

            # A large sibling cannot turn an explicit partial response into
            # an unmarked legacy answer. Never copy arbitrary values here.
            markers = bounded_response_markers(trace.tags)
            fallback.update(redact_structure(markers, mode=mode, secret=secret))
        sanitized_tags = fallback
    trace.tags = sanitized_tags
    return trace


def sanitize_judgment(
    judgment: Judgment,
    mode: RedactionMode = "redact",
    secret: str | None = None,
) -> Judgment:
    """Redact content-bearing judge output without changing evaluator identity."""
    from verdict.evaluator_identity import validate_identity

    validate_identity(vars(judgment))
    judgment.evaluator_config = redact_structure(judgment.evaluator_config)
    for field in ("rubric_name", "rubric_version", "evaluator_provider", "judge_models", "expected_dimensions"):
        setattr(judgment, field, redact_structure(getattr(judgment, field)))
    validate_identity(vars(judgment))
    judgment.error = redact_structure(judgment.error, mode=mode, secret=secret)
    for dimension in judgment.dimensions:
        dimension.judge_model = redact_structure(dimension.judge_model) or ""
        dimension.name = redact_structure(dimension.name) or ""
        dimension.reasoning = redact_structure(dimension.reasoning, mode=mode, secret=secret) or ""
    return judgment


def sanitize_span(
    span: SpanRecord,
    mode: RedactionMode = "redact",
    secret: str | None = None,
) -> SpanRecord:
    """Redact manual-span names, nested attributes, and errors in place."""
    span.name = redact_structure(span.name, mode=mode, secret=secret) or ""
    span.parent_name = redact_structure(span.parent_name, mode=mode, secret=secret)
    span.error = redact_structure(span.error, mode=mode, secret=secret)
    sanitized_attributes = redact_structure(span.attributes, mode=mode, secret=secret)
    # See sanitize_trace: preserve the marker instead of wiping every sibling
    # attribute and leaving no evidence that anything was dropped.
    span.attributes = (
        sanitized_attributes
        if isinstance(sanitized_attributes, dict)
        else {"verdict.redaction_status": str(sanitized_attributes)}
    )
    return span


def _sanitize_agent_capture(
    capture: AgentRunBundle | AgentCaptureBatch,
    mode: RedactionMode = "redact",
    secret: str | None = None,
) -> AgentRunBundle | AgentCaptureBatch:
    """Return detached agent evidence with every content field sanitized."""

    run = replace(
        capture.run,
        agent_name=redact_structure(capture.run.agent_name, mode=mode, secret=secret) or "",
        agent_version=redact_structure(capture.run.agent_version, mode=mode, secret=secret) or "",
        service_name=redact_structure(capture.run.service_name, mode=mode, secret=secret) or "",
        environment=redact_structure(capture.run.environment, mode=mode, secret=secret) or "",
    )
    turns = []
    for turn in capture.turns:
        progress = redact_structure(turn.progress_redacted, mode=mode, secret=secret)
        if progress is not None and len(progress.encode("utf-8")) > 4_096:
            progress = "<REDACTED>"
        turns.append(replace(
            turn,
            user_request_redacted=redact_structure(turn.user_request_redacted, mode=mode, secret=secret),
            final_response_redacted=redact_structure(turn.final_response_redacted, mode=mode, secret=secret),
            progress_redacted=progress,
        ))
    events = []
    for event in capture.events:
        attributes = sanitize_agent_event_attributes(
            event.event_type,
            event.attributes,
            mode=mode,
            secret=secret,
        )
        events.append(replace(event, attributes=attributes))
    return type(capture)(
        session=capture.session,
        run=run,
        turns=tuple(turns),
        events=tuple(events),
    )


def sanitize_agent_run_bundle(
    bundle: AgentRunBundle,
    mode: RedactionMode = "redact",
    secret: str | None = None,
) -> AgentRunBundle:
    """Return a detached bundle with every content-bearing field sanitized."""
    sanitized = _sanitize_agent_capture(bundle, mode=mode, secret=secret)
    assert isinstance(sanitized, type(bundle))
    return sanitized


def sanitize_agent_capture_batch(
    batch: AgentCaptureBatch,
    mode: RedactionMode = "redact",
    secret: str | None = None,
) -> AgentCaptureBatch:
    """Return a detached append batch with content sanitized."""
    sanitized = _sanitize_agent_capture(batch, mode=mode, secret=secret)
    assert isinstance(sanitized, type(batch))
    return sanitized
