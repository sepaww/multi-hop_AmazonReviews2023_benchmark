from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmark_paper.paths import RELEASE_ROOT


ROOT = RELEASE_ROOT
DEFAULT_TASKS = ROOT / "data" / "tasks" / "out_of_domain" / "ood200_v3.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts" / "analysis" / "ood200_diversity"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            payload = json.loads(line)
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _same_value(left: Any, right: Any) -> bool:
    return str(left) == str(right)


def _step_outputs(step: dict[str, Any]) -> dict[str, Any]:
    outputs = step.get("outputs")
    return outputs if isinstance(outputs, dict) else {}


def _step_inputs(step: dict[str, Any]) -> dict[str, Any]:
    inputs = step.get("inputs")
    return inputs if isinstance(inputs, dict) else {}


def _trace_sources(row: dict[str, Any]) -> dict[str, Any]:
    start_inputs = row.get("start_inputs") if isinstance(row.get("start_inputs"), dict) else {}
    final_answer = row.get("final_answer") if isinstance(row.get("final_answer"), dict) else {}
    chain = row.get("logic_chain") if isinstance(row.get("logic_chain"), list) else []

    known: dict[str, tuple[Any, int | None]] = {
        key: (value, None) for key, value in start_inputs.items()
    }
    final_sources: dict[str, int | None] = {}
    all_final_available_at: int | None = None

    for key, value in final_answer.items():
        if key in known and _same_value(known[key][0], value):
            final_sources[key] = None

    if final_answer and len(final_sources) == len(final_answer):
        all_final_available_at = 0

    for step_index, step in enumerate(chain, start=1):
        for key, value in _step_outputs(step).items():
            known[key] = (value, step_index)
        for key, value in final_answer.items():
            if key not in final_sources and key in known and _same_value(known[key][0], value):
                final_sources[key] = known[key][1]
        if final_answer and len(final_sources) == len(final_answer) and all_final_available_at is None:
            all_final_available_at = step_index

    return {
        "final_sources": final_sources,
        "missing_final_fields": sorted(set(final_answer) - set(final_sources)),
        "all_final_available_at": all_final_available_at,
    }


def _dependency_closure(row: dict[str, Any], final_sources: dict[str, int | None]) -> set[int]:
    chain = row.get("logic_chain") if isinstance(row.get("logic_chain"), list) else []
    start_inputs = row.get("start_inputs") if isinstance(row.get("start_inputs"), dict) else {}
    required_steps = {source for source in final_sources.values() if isinstance(source, int)}

    outputs_by_step: dict[int, dict[str, Any]] = {
        index: _step_outputs(step) for index, step in enumerate(chain, start=1)
    }

    queue = list(required_steps)
    while queue:
        step_index = queue.pop()
        if step_index < 1 or step_index > len(chain):
            continue
        inputs = _step_inputs(chain[step_index - 1])
        for input_key, input_value in inputs.items():
            if input_key in start_inputs and _same_value(start_inputs[input_key], input_value):
                continue
            provider: int | None = None
            for previous_index in range(step_index - 1, 0, -1):
                outputs = outputs_by_step.get(previous_index, {})
                if input_key in outputs and _same_value(outputs[input_key], input_value):
                    provider = previous_index
                    break
            if provider is not None and provider not in required_steps:
                required_steps.add(provider)
                queue.append(provider)
    return required_steps


def _check_row(row: dict[str, Any]) -> dict[str, Any]:
    chain = row.get("logic_chain") if isinstance(row.get("logic_chain"), list) else []
    final_answer = row.get("final_answer") if isinstance(row.get("final_answer"), dict) else {}
    traced = _trace_sources(row)
    final_sources = traced["final_sources"]
    required_steps = _dependency_closure(row, final_sources)
    all_steps = set(range(1, len(chain) + 1))
    redundant_steps = sorted(all_steps - required_steps)
    start_leaked_fields = sorted(key for key, source in final_sources.items() if source is None)
    all_final_available_at = traced["all_final_available_at"]
    redundant_suffix = (
        all_final_available_at is not None
        and len(chain) > 0
        and all_final_available_at < len(chain)
    )
    requested_by_step = row.get("requested_answer_fields_by_step")
    requested_empty_steps: list[int] = []
    if isinstance(requested_by_step, list):
        requested_empty_steps = [
            index
            for index, fields in enumerate(requested_by_step, start=1)
            if not fields and index != 1
        ]

    return {
        "instance_id": row.get("instance_id"),
        "template_id": row.get("template_id"),
        "tool_count": len(chain),
        "tables_used": " -> ".join(str(step.get("table") or "") for step in chain),
        "final_field_count": len(final_answer),
        "missing_final_fields": ";".join(traced["missing_final_fields"]),
        "start_leaked_fields": ";".join(start_leaked_fields),
        "all_final_available_at_step": all_final_available_at if all_final_available_at is not None else "",
        "required_step_indices": ";".join(str(value) for value in sorted(required_steps)),
        "redundant_step_indices": ";".join(str(value) for value in redundant_steps),
        "requested_empty_step_indices": ";".join(str(value) for value in requested_empty_steps),
        "has_redundant_suffix": int(bool(redundant_suffix)),
        "has_any_redundancy_flag": int(
            bool(redundant_steps or start_leaked_fields or traced["missing_final_fields"] or redundant_suffix)
        ),
    }


def _write_report(path: Path, rows: list[dict[str, Any]], *, source: Path) -> None:
    flagged = [row for row in rows if int(row["has_any_redundancy_flag"])]
    redundant_steps = [row for row in rows if row["redundant_step_indices"]]
    leaked = [row for row in rows if row["start_leaked_fields"]]
    missing = [row for row in rows if row["missing_final_fields"]]
    suffix = [row for row in rows if int(row["has_redundant_suffix"])]

    by_template: dict[str, int] = defaultdict(int)
    for row in flagged:
        by_template[str(row["template_id"])] += 1

    lines = [
        "# Task Chain Redundancy Check",
        "",
        f"- Source: `{source}`",
        f"- Rows checked: `{len(rows)}`",
        f"- Rows with any flag: `{len(flagged)}`",
        f"- Rows with structurally redundant steps: `{len(redundant_steps)}`",
        f"- Rows where final fields appear in start inputs: `{len(leaked)}`",
        f"- Rows with missing final field provenance: `{len(missing)}`",
        f"- Rows where all final fields are available before the final step: `{len(suffix)}`",
        "",
        "This is a conservative structural check. It detects obvious redundancy in the recorded chain, but it does not prove global optimality over all possible alternative tool paths.",
        "",
        "## Flagged Rows",
        "",
        "| Instance | Template | Redundant steps | Start-leaked fields | All final fields available at | Missing final fields |",
        "|---|---|---|---|---:|---|",
    ]
    for row in flagged[:100]:
        lines.append(
            f"| `{row['instance_id']}` | `{row['template_id']}` | `{row['redundant_step_indices'] or '-'}` | "
            f"`{row['start_leaked_fields'] or '-'}` | `{row['all_final_available_at_step'] or '-'}` | "
            f"`{row['missing_final_fields'] or '-'}` |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect obvious redundant steps in benchmark task chains.")
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    parser.add_argument("--csv-out", default=str(DEFAULT_OUTPUT_DIR / "ood200_chain_redundancy_check.csv"))
    parser.add_argument("--report-md", default=str(DEFAULT_OUTPUT_DIR / "ood200_chain_redundancy_check.md"))
    args = parser.parse_args()

    task_path = Path(args.tasks)
    rows = [_check_row(row) for row in _read_jsonl(task_path)]

    csv_path = Path(args.csv_out)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    _write_report(Path(args.report_md), rows, source=task_path)
    print(f"Rows checked: {len(rows)}")
    print(f"Flagged rows: {sum(int(row['has_any_redundancy_flag']) for row in rows)}")
    print(f"CSV: {csv_path.resolve()}")
    print(f"Report: {Path(args.report_md).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
