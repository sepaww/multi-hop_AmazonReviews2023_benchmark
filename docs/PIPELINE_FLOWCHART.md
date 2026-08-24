# File/function flow: templates to benchmark logs

```mermaid
flowchart TD
  DB[(local SQLite database)] --> ST[chain_pipeline.py\nbuild_chain_templates]
  DB --> CT[chroma_chain_pipeline.py\nbuild_chroma_chain_templates]
  CH[(local Chroma store)] --> CT
  DB --> OT[ood_extension_pipeline.py\nbuild_ood_extension_templates]
  CH --> OT
  ST --> I[generate_chain_instances]
  CT --> I2[generate_chroma_chain_instances]
  OT --> I3[generate_ood_extension_instances]
  I --> Q[question_generation.py\ngenerate_questions_for_instances]
  I2 --> Q
  I3 --> Q
  Q --> V[generate_question_variants_for_instances]
  V --> TASKS[(data/tasks/**/*.jsonl)]
  TASKS --> AG[agents/runtime.py\nload_instance_context + run_agent_benchmark]
  AG --> LOGS[(logs/train + logs/test)]
```

## Exact responsibilities

| Stage | File | Main functions | Output |
|---|---|---|---|
| SQL templates | `src/benchmark/tasks/chain_pipeline.py` | `build_chain_templates()`, `generate_chain_instances()` | Grounded logic chains |
| SQL/vector templates | `chroma_chain_pipeline.py` | `build_chroma_chain_templates()`, `generate_chroma_chain_instances()` | Retrieval-grounded chains |
| OOD templates | `ood_extension_pipeline.py` | `build_ood_extension_templates()`, `generate_ood_extension_instances()` | Structurally novel OOD chains |
| Questions | `question_generation.py` | `build_question_prompt()`, `build_chroma_question_prompt()`, `OllamaQuestionGenerator`, `generate_*_questions_for_instances()` | Direct questions |
| Variants | same file | `build_conversational_variant_prompt()`, `generate_question_variants_for_instances()` | Conversational forms |
| Agent runs | `agents/runtime.py` | `load_instance_context()`, `build_runtime_tools()`, `run_agent_benchmark()` | Answer, tool-call chain, expected metadata |
| Optional judge | `judge/pipeline.py` | `evaluate_run_file()`, `evaluate_run_files()` | Separate quality report; not a note input |

The benchmark release ends at task and trajectory generation. The companion memory
release consumes training logs to build evolved or no-evolution snapshots. OOD200 is
loaded directly from `data/tasks/out_of_domain/ood200_v3.jsonl`, so there is no OOD
run-log folder.
