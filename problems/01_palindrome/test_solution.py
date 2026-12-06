"""Locked unit tests for the palindrome challenge."""

from solution import is_palindrome


def test_simple_palindromes() -> None:
    assert is_palindrome("racecar") is True
    assert is_palindrome("level") is True


def test_non_palindromes() -> None:
    assert is_palindrome("python") is False
    assert is_palindrome("hello") is False


def test_ignores_case_spaces_and_punctuation() -> None:
    assert is_palindrome("A man, a plan, a canal: Panama!") is True
    assert is_palindrome("No 'x' in Nixon") is True
    assert is_palindrome("race a car") is False


def test_numbers_and_edge_cases() -> None:
    assert is_palindrome("") is True
    assert is_palindrome("   !!! ") is True
    assert is_palindrome("a") is True
    assert is_palindrome("12321") is True
    assert is_palindrome("12345") is False
