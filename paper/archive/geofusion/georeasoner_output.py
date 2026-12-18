"""Recover an explicit country field without consulting image labels.

The author's prompt shows a single-quoted Python dict, not valid JSON. An
apostrophe or truncation in reasons must not invalidate an earlier country.
Only the first answer object is considered; country mentions in reasons,
missing/empty countries and malformed country values are never guessed.
"""
from __future__ import annotations

import ast


def _quoted(text, pos):
    if pos >= len(text) or text[pos] not in "\"'":
        raise ValueError("Expected a quoted scalar")
    begin, quote = pos, text[pos]
    pos += 1
    escaped = False
    while pos < len(text) and pos - begin <= 2048:
        char = text[pos]
        if char == quote and not escaped:
            value = ast.literal_eval(text[begin:pos + 1])
            if not isinstance(value, str):
                raise ValueError("Expected string")
            return value, pos + 1
        if char == "\\" and not escaped:
            escaped = True
        else:
            escaped = False
        pos += 1
    raise ValueError("Unterminated string")


def explicit_country(text):
    start = text.find("{")
    if start < 0:
        return None, "no_answer_object"
    candidate = text[start:].strip().removesuffix(chr(96) * 3).rstrip()
    try:
        node = ast.parse(candidate, mode="eval").body
        if isinstance(node, ast.Dict):
            keys = [ast.literal_eval(k) if isinstance(k, ast.Constant) else None for k in node.keys]
            selected = [i for i, key in enumerate(keys) if key == "country"]
            if len(selected) > 1:
                return None, "duplicate_country"
            if len(selected) == 1:
                value = ast.literal_eval(node.values[selected[0]])
                if isinstance(value, str):
                    return value, "parsed_object"
                return None, "non_string_country"
            return None, "missing_country"
    except (SyntaxError, ValueError, TypeError, RecursionError):
        pass
    pos, country, seen = start + 1, None, False
    def space(p):
        while p < len(text) and text[p].isspace():
            p += 1
        return p
    for _ in range(16):
        try:
            pos = space(pos)
            if pos >= len(text) or text[pos] == "}":
                break
            key, pos = _quoted(text, pos)
            pos = space(pos)
            if pos >= len(text) or text[pos] != ":":
                break
            pos = space(pos + 1)
            if key == "country" and seen:
                return None, "duplicate_country"
            value, end = _quoted(text, pos)
            end = space(end)
            if key == "country":
                if (end >= len(text) or text[end] not in ",}"
                        or len(value) > 120 or any(c in value for c in "{}[]\r\n")):
                    return None, "malformed_country"
                country, seen = value, True
            elif end >= len(text) or text[end] not in ",}":
                break
            if text[end] == "}":
                break
            pos = end + 1
        except (SyntaxError, ValueError, TypeError):
            break
    return (country, "country_field_prefix") if seen else (None, "unrecoverable_country")
