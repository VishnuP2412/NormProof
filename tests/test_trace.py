import json

import pytest

from normproof.trace import append_jsonl_trace


def test_append_jsonl_trace_creates_parent_and_appends_records(tmp_path):
    trace_file = tmp_path / "nested" / "runs.jsonl"

    append_jsonl_trace(trace_file, {"run_id": "one", "status": "answered"})
    append_jsonl_trace(trace_file, {"run_id": "two", "status": "error"})

    records = [
        json.loads(line)
        for line in trace_file.read_text(encoding="utf-8").splitlines()
    ]
    assert records == [
        {"run_id": "one", "status": "answered"},
        {"run_id": "two", "status": "error"},
    ]


def test_append_jsonl_trace_rejects_non_json_numbers(tmp_path):
    with pytest.raises(ValueError, match="Out of range float"):
        append_jsonl_trace(tmp_path / "runs.jsonl", {"latency": float("nan")})
