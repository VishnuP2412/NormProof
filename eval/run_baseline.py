import json
import sys
import time
from pathlib import Path

from normproof.baseline import answer_question


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CASES_FILE = PROJECT_ROOT / "eval" / "cases.jsonl"
INDEX_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "index.jsonl"
)
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
RESULTS_FILE = RESULTS_DIR / "baseline.jsonl"


def read_cases(cases_file):
    cases = []

    with cases_file.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line in file:
            if line.strip():
                cases.append(json.loads(line))

    return cases


def write_result(result, results_file):
    with results_file.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            json.dumps(
                result,
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
        )


def main():
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if RESULTS_FILE.exists():
        RESULTS_FILE.unlink()

    cases = read_cases(CASES_FILE)

    successful = 0
    failed = 0
    latencies = []

    for number, case in enumerate(
        cases,
        start=1,
    ):
        started_at = time.perf_counter()

        try:
            result = answer_question(
                question=case["question"],
                index_file=INDEX_FILE,
                top_k=5,
                language=case.get("language"),
            )

            result["case_id"] = case["id"]
            result["case_type"] = case["type"]
            result["status"] = "success"

            successful += 1
            latencies.append(
                result["latency_seconds"]
            )

        except Exception as exc:
            result = {
                "case_id": case["id"],
                "question": case["question"],
                "case_type": case["type"],
                "status": "error",
                "error": str(exc),
                "latency_seconds": (
                    time.perf_counter() - started_at
                ),
            }

            failed += 1

        write_result(
            result,
            RESULTS_FILE,
        )

        print(
            f"{number}/{len(cases)} "
            f"{case['id']} "
            f"{result['status']}",
            flush=True,
        )

    print()
    print("cases:", len(cases))
    print("successful:", successful)
    print("failed:", failed)

    if latencies:
        sorted_latencies = sorted(latencies)

        p50_index = len(sorted_latencies) // 2
        p95_index = int(
            len(sorted_latencies) * 0.95
        )

        if p95_index >= len(sorted_latencies):
            p95_index = len(sorted_latencies) - 1

        print(
            "latency_p50_seconds:",
            sorted_latencies[p50_index],
        )
        print(
            "latency_p95_seconds:",
            sorted_latencies[p95_index],
        )

    print("results_file:", RESULTS_FILE)


if __name__ == "__main__":
    main()