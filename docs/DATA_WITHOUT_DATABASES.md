# Using the release without SQL or Chroma

The generated databases are required only for live tool execution. The frozen benchmark
interface is deliberately portable.

## Evaluation rows

`data/evaluation/` contains:

- `train_v3.jsonl`: 334 rows
- `test_v3.jsonl`: 130 rows
- `test_ood_v3.jsonl`: 200 rows
- `manifest_v3.json`: counts, paths, provenance, and SHA-256 values

Each row includes the question and conversational variant, expected answer, expected
tool names and sources, hop count, group, task provenance, and—where available—the
frozen source-log path and hash. These rows can be loaded as ordinary JSONL by any
language or ML framework.

## Canonical task pools

The six files under `data/tasks/` contain 685 candidate tasks. They retain the
start inputs, full logic chain, tables or collections used, expected final answer,
question, and question variant. The fixed evaluation rows select 664 unique tasks; 21
in-domain candidates are intentionally unassigned.

## Frozen trajectories

The 464 JSON files under `logs/train/` and `logs/test/` contain the original
single-agent trajectories:

- question and final answer;
- structured tool-call chain, arguments, results, and errors;
- reasoning and streamed model output;
- token usage and active-tool settings; and
- expected instance, answer, tools, and logic chain.

They support offline behavior analysis, tool-routing evaluation, error studies, token
analysis, new judge policies, and comparison with external retrieval methods. OOD has
no frozen agent logs and is evaluated from its portable task rows.

## What cannot be done without databases

Without `data/benchmark.db` and `data/chroma/`, users cannot execute the benchmark
tools, verify expected answers against live backing rows, run a freshly grounded agent,
or resample database-grounded chains. The Web UI still serves the task inspector, while
SQL, Chroma, and retrieval panels report the missing stores.

