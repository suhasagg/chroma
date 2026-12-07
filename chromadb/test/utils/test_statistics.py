from typing import Any, Dict, List

import pytest

from chromadb.utils.statistics import _collect_statistics, _format_statistics

MIXED_TYPE_RECORDS: List[Dict[str, Any]] = [
    {"key": "status", "value": "1", "type": "int", "count": 2},
    {"key": "status", "value": "1", "type": "str", "count": 5},
    {"key": "status", "value": "2", "type": "int", "count": 3},
    {"key": "tokens", "value": "7", "value_label": "cat", "type": "sparse", "count": 4},
    {"key": "summary", "value": "total_count", "type": "int", "count": 10},
]


def _aggregate(records: List[Dict[str, Any]], include_types: bool) -> Dict[str, Any]:
    typed_counts: Dict[str, Dict[str, Dict[str, int]]] = {}
    summary: Dict[str, Any] = {}
    # one page per record: pagination may separate values that share a label
    for record in records:
        _collect_statistics([record, None], typed_counts, summary)
    return {
        "statistics": _format_statistics(typed_counts, include_types),
        "summary": summary,
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_values_sharing_a_label_are_summed_by_default(reverse: bool) -> None:
    records = MIXED_TYPE_RECORDS[::-1] if reverse else MIXED_TYPE_RECORDS

    assert _aggregate(records, include_types=False) == {
        "statistics": {
            "status": {"1": {"count": 7}, "2": {"count": 3}},
            "tokens": {"cat": {"count": 4}},
        },
        "summary": {"total_count": 10},
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_include_types_keeps_counts_per_value_type(reverse: bool) -> None:
    records = MIXED_TYPE_RECORDS[::-1] if reverse else MIXED_TYPE_RECORDS

    assert _aggregate(records, include_types=True) == {
        "statistics": {
            "status": {
                "1": {"int": {"count": 2}, "str": {"count": 5}},
                "2": {"int": {"count": 3}},
            },
            "tokens": {"cat": {"sparse": {"count": 4}}},
        },
        "summary": {"total_count": 10},
    }


def test_incomplete_records_are_skipped() -> None:
    records: List[Dict[str, Any]] = [
        {"key": "status", "value": "1", "count": 2},
        {"key": "status", "type": "int", "count": 2},
        {"key": "status", "value": "1", "type": "int"},
    ]

    assert _aggregate(records, include_types=False) == {"statistics": {}, "summary": {}}
