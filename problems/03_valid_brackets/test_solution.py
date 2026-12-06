"""Locked unit tests for the valid_brackets challenge."""

from solution import is_valid_brackets


def test_valid_simple_and_nested() -> None:
    assert is_valid_brackets("()") is True
    assert is_valid_brackets("()[]{}") is True
    assert is_valid_brackets("{[()]}") is True


def test_invalid_ordering_and_unclosed() -> None:
    assert is_valid_brackets("(]") is False
    assert is_valid_brackets("([)]") is False
    assert is_valid_brackets("(") is False
    assert is_valid_brackets("]") is False


def test_ignores_non_bracket_characters() -> None:
    assert is_valid_brackets("print(items[0] + {'a': 1})") is True
    assert is_valid_brackets("broken(items[0)]") is False


def test_empty_and_no_brackets() -> None:
    assert is_valid_brackets("") is True
    assert is_valid_brackets("hello world 123") is True
