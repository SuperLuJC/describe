from __future__ import annotations

import json


class JSONExtractionError(ValueError):
    """Raised when valid JSON cannot be extracted from an LVLM response."""
    pass


def extract_json(text: str) -> dict:
    """Extract a JSON object from an LVLM response that may contain extra text.

    Handles common LVLM output patterns:
    - Pure JSON: ``{"key": "value"}``
    - Markdown-fenced: `` ```json\\n{...}\\n``` ``
    - Leading/trailing text: ``Here: {"key": "value"} more text``
    - Nested braces inside string values

    Args:
        text: The raw response string from an LVLM.

    Returns:
        The parsed JSON dict.

    Raises:
        JSONExtractionError: If no JSON object can be found or parsed.
    """
    if not text or not text.strip():
        raise JSONExtractionError("Empty response text")

    text = text.strip()

    # Find the first '{'
    start = text.find("{")
    if start == -1:
        # No object found — try array
        arr_start = text.find("[")
        if arr_start != -1:
            result = _extract_bracketed(text, arr_start, "[", "]")
            parsed = json.loads(result)
            # If it's an array with one object, return that object
            if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
                return parsed[0]
            raise JSONExtractionError(
                f"Expected a JSON object but found an array: {result[:200]}")
        raise JSONExtractionError(
            f"No JSON object found in response: {text[:200]}")

    try:
        json_str = _extract_bracketed(text, start, "{", "}")
        return json.loads(json_str)
    except (json.JSONDecodeError, JSONExtractionError) as e:
        # Try removing markdown fences and retry
        cleaned = _strip_markdown_fences(text)
        if cleaned != text:
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                pass
        raise JSONExtractionError(
            f"Failed to parse JSON from response: {e}\n"
            f"Response preview: {text[:300]}") from e


def _extract_bracketed(text: str, start: int, open_b: str, close_b: str) -> str:
    """Extract substring from start to the matching close bracket.

    Correctly skips brackets inside quoted strings.
    """
    in_string = False
    escape_next = False
    depth = 0

    for i in range(start, len(text)):
        ch = text[i]

        if escape_next:
            escape_next = False
            continue

        if ch == "\\":
            escape_next = True
            continue

        if ch == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if ch == open_b:
            depth += 1
        elif ch == close_b:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]

    raise JSONExtractionError(
        f"Unmatched '{open_b}': no closing '{close_b}' found "
        f"(depth={depth} after position {start})")


def _strip_markdown_fences(text: str) -> str:
    """Remove ```json ... ``` wrappers from text."""
    text = text.strip()
    # Remove opening fence
    if text.startswith("```"):
        # Find end of opening fence line
        nl = text.find("\n")
        if nl != -1:
            text = text[nl + 1:]
    # Remove closing fence
    if text.rstrip().endswith("```"):
        text = text.rstrip()[:-3].strip()
    return text
