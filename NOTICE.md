# Notices and attribution boundaries

This notice identifies material and attribution boundaries discovered during the
release audit. It is not a license and grants no permissions.

## Project metadata

- Release: Multi-Hop Tool Routing Benchmark, final v3 (`1.1.0`)
- Associated work: Tarmo Lindfors, *Evaluating Memory-Augmented Retrieval for Multi-Hop
  Tool Routing*, Master’s thesis, University of Helsinki, August 10, 2026.
- Project-owned software and documentation: MIT License; see `LICENSE`.

The author metadata above must not be read as a determination that no other person or
institution holds rights in the code or artifacts.

## Amazon Reviews 2023

The benchmark is derived from Amazon Reviews 2023 and its associated metadata. The
upstream work is described by Hou, Li, He, Yan, Chen, and McAuley, “Bridging Language
and Items for Retrieval and Recommendation,” arXiv:2403.03952 (2024).

Upstream resources:

- <https://amazon-reviews-2023.github.io/>
- <https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023>

McAuley Lab states that the dataset was made available primarily for research, notes
its widespread academic use, and has explicitly indicated that use in an academic
thesis presents no issue. The lab also states that it is not in a position to assign a
formal license to the dataset or dictate its terms of use:

- <https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/discussions/1>

The final-v3 task files and agent logs are included here for research reproducibility
and can contain derived source text and identifiers. Users should cite the upstream
dataset and paper and follow applicable ethical and legal standards. No formal upstream
dataset license is claimed by this release; users considering a full source-data mirror
or non-research use should check the current upstream guidance for that use case.

## A-MEM and the companion release

The associated thesis evaluates an adaptation of A-MEM (Xu, Liang, Mei, Gao, Tan, and
Zhang, “A-MEM: Agentic Memory for LLM Agents,” 2025). Memory-construction code,
snapshots, and memory-retrieval experiments belong to the separately packaged companion
release. References to A-MEM concepts or visualization fields in this benchmark bundle
do not license that upstream project or the companion’s contents.

## Models and software dependencies

Ollama model names in configuration and logs identify external model artifacts; model
weights are not included. Obtain models from their provider and review their applicable
terms separately.

Python dependencies are installed from their respective distributions and are not
vendored here. Each dependency remains governed by its own license. The version
constraints in `pyproject.toml` and `constraints.txt` are reproducibility metadata, not
a third-party license inventory or SBOM.

## Generated outputs

Figures, task prompts, expected answers, and run logs may combine project-authored,
upstream-derived, and model-generated content. Applying a future project code license
must not be represented as relicensing third-party components.
