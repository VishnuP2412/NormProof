import json
from pathlib import Path


def append_jsonl_trace(trace_file, record):
    if not isinstance(trace_file, Path):
        raise TypeError("trace_file must be a pathlib.Path")
    if not isinstance(record, dict):
        raise TypeError("record must be a dictionary")

    trace_file.parent.mkdir(parents=True, exist_ok=True)
    with trace_file.open("a", encoding="utf-8", newline="\n") as file:
        file.write(
            json.dumps(
                record,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        )