# Multi-Hop Tool Routing Benchmark

This is the benchmark release for *Evaluating Memory-Augmented Retrieval for
Multi-Hop Tool Routing*. It contains the 20-tool catalogue, corrected final-v3 task
pools, fixed 334/130/200 evaluation interface, frozen train/test agent trajectories,
benchmark runtime, log generation, and benchmark-only figure code.

The populated SQLite database and Chroma store are downloadable from releases. The frozen tasks,
questions, expected tool sets, answers, and logs remain directly usable without them.

## Install and verify

Use Python 3.10–3.12:

```bash
python -m pip install -c constraints.txt -e ".[figures]"
amazon-benchmark print-tools
amazon-benchmark validate-artifacts
```

The constraints file records the release environment. The authoritative agent logs
used `qwen3.5:9b`, single-agent mode, temperature `0.0`, and at most 10 results per
tool call.

## Capabilities

Without generated databases, users can:

- load the portable `data/evaluation/*.jsonl` train/test/OOD interface;
- analyze full task logic chains and expected answers under `data/tasks/`;
- inspect frozen tool calls, outputs, reasoning, answers, and token use under `logs/`;
- run tool-routing or external supervised evaluations over the questions and labels;
- rejudge frozen logs with an Ollama judge; and
- regenerate benchmark figures.

With the exact generated databases at `data/benchmark.db` and `data/chroma/`, users
can additionally execute tools, serve MCP, use the Web UI's optional database and
retrieval inspectors, run fresh agents, and generate newly grounded tasks. The Web UI's
primary final-v3 task and chain explorer works without either database.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for commands and
[docs/DATA_WITHOUT_DATABASES.md](docs/DATA_WITHOUT_DATABASES.md) for the portable data
contract. The file/function flow is in
[docs/PIPELINE_FLOWCHART.md](docs/PIPELINE_FLOWCHART.md).

## Layout

- `src/benchmark/`: database, vector store, tools, task generation, agent, judge, MCP,
  read-only benchmark explorer, schemas, and validation.
- `src/benchmark_paper/`: benchmark-only figures and analyses.
- `data/tasks/`: six corrected authoritative final-v3 task pools.
- `data/evaluation/`: frozen 334 train / 130 test / 200 OOD evaluation rows.
- `logs/train/`, `logs/test/`: 464 frozen agent trajectories; OOD has no frozen logs.
- `scripts/`: thin launchers for paper figures and analyses.
- `artifacts/figures/`: ignored output from the benchmark figure generator.
- `artifacts/reproduced/`: ignored scratch destination for other newly generated outputs.

Regenerate benchmark figures without databases:

```bash
python scripts/make_benchmark_paper_figures.py
```

## Safety and generated state

The release contains no credentials, environment files, populated SQL database, or
Chroma persistence directory. Services bind to local endpoints by default. Generated
commands write under the ignored `artifacts/figures/` or `artifacts/reproduced/` trees,
and the Web UI exposes read-only task exploration plus optional database inspection
endpoints.

`amazon-benchmark validate-artifacts` checks the final-v3 schemas, frozen hashes,
record counts, split uniqueness, and source-log provenance. Supply any credentials for
external services outside the release rather than committing them.

## Licensing and research data

The project-owned software and documentation are released under the
[MIT License](LICENSE). Amazon Reviews 2023 is made available by its publisher primarily
for research and is widely used academically, but it has no formally assigned dataset
license. The derived tasks and logs are included for research reproducibility. Cite the
upstream dataset and follow its current guidance and applicable ethical and legal
standards; see [NOTICE.md](NOTICE.md).
