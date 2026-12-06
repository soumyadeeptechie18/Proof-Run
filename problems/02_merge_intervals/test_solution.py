"""Locked unit tests for the merge_intervals challenge."""

from solution import merge_intervals


def test_empty_and_single() -> None:
    assert merge_intervals([]) == []
    assert merge_intervals([[2, 5]]) == [[2, 5]]


def test_merges_overlapping_and_unsorted() -> None:
    assert merge_intervals([[8, 10], [1, 3], [2, 6], [15, 18]]) == [
        [1, 6],
        [8, 10],
        [15, 18],
    ]


def test_merges_touching_intervals() -> None:
    assert merge_intervals([[1, 3], [3, 5]]) == [[1, 5]]


def test_handles_nested_and_duplicate_intervals() -> None:
    assert merge_intervals([[1, 10], [2, 4], [5, 7], [1, 10]]) == [[1, 10]]


def test_disjoint_intervals_remain_separate() -> None:
    assert merge_intervals([[5, 6], [1, 2], [9, 10]]) == [[1, 2], [5, 6], [9, 10]]
