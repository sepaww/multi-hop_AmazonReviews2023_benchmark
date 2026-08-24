# Reproducibility

## Environment

Use Python 3.10–3.12 from the release root:

```bash
python -m pip install -c constraints.txt -e ".[figures]"
```

The constraints file pins the Python environment used by this release. External Ollama
artifacts are not bundled. The authoritative frozen agent trajectories record:

- agent model: `qwen3.5:9b`
- setting: `single`
- temperature: `0.0`
- maximum results per tool call: `10`
- embedding model: `all-minilm:l12-v2`
- token-aware chunking tokenizer: `sentence-transformers/all-MiniLM-L6-v2`
- tokenizer revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`

Install the Ollama models before database-backed execution:

```bash
ollama pull qwen3.5:9b
ollama pull all-minilm:l12-v2
```

Model weights, Ollama versions, and hardware kernels can still affect newly generated
LLM text. Frozen logs and checksummed evaluation files are the authoritative record.

## Verify the frozen release

```bash
amazon-benchmark validate-artifacts
```

Validation covers all task and evaluation JSONL files, the evaluation manifest, all 464
frozen logs, manifest record counts and SHA-256 values, split uniqueness, and each
evaluation row's source-log hash.

Expected counts:

| Split | Rows | Frozen logs |
|---|---:|---:|
| train | 334 | 334 |
| test | 130 | 130 |
| test_ood | 200 | 0 |

## Database-backed execution

Place exact generated stores at:

```text
data/benchmark.db
data/chroma/
```

Then verify the live schema and collections:

```bash
amazon-benchmark check
amazon-benchmark generate-tool-specs
```

Run one authoritative-style task:

```bash
amazon-benchmark run-agent \
  --setting single \
  --model qwen3.5:9b \
  --temperature 0 \
  --max-results 10 \
  --instance-id cr_pd_01_0003 \
  --source-file data/tasks/in_domain/product_description_search_v3.jsonl
```

New logs are written under `artifacts/reproduced/runs/`; frozen `logs/train/` and
`logs/test/` are never overwritten.

To rebuild databases from upstream data instead of using exact stores:

```bash
amazon-benchmark init
amazon-benchmark populate --reviews-per-category 1000 --insert-batch-size 200
amazon-benchmark populate-chroma --docs-per-category 1000 --upsert-batch-size 200
amazon-benchmark check
```

This reconstructs a compatible benchmark, not a byte-identical archive: upstream
downloads currently resolve the Amazon Reviews 2023 `main` branch, and some generated
timestamps vary. Exact stores are required when exact backing rows matter.

## Database-free reproduction

These do not open SQL or Chroma:

```bash
amazon-benchmark print-tools
amazon-benchmark validate-artifacts
python scripts/make_benchmark_paper_figures.py
python scripts/make_ood200_chain_diversity_plots.py
```

Question PCA additionally requires the Ollama embedding model but not the databases:

```bash
python scripts/make_question_pca_comparison.py
```

Frozen logs can be rejudged without databases:

```bash
amazon-benchmark judge-runs \
  --logs-root logs \
  --pattern "*.json" \
  --model qwen3:8b \
  --temperature 0 \
  --output artifacts/reproduced/judge_summary.json
```

The explicit `*.json` pattern is required because frozen files use instance IDs rather
than the `run_*.json` naming used for newly generated logs.

All task-generation commands default to `artifacts/reproduced/`. Authoritative final-v3
files under `data/` and frozen files under `logs/` are treated as read-only.
