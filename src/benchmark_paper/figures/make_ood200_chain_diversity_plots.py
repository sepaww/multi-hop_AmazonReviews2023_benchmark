"""Generate the final-v3 OOD200 chain-diversity figures."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import MDS

from benchmark.release_data import load_fixed_split_task_rows
from benchmark_paper.paths import RELEASE_ROOT


ROOT = RELEASE_ROOT
OUT_DIR = ROOT / "artifacts" / "figures" / "ood200_diversity"
DEFAULT_OOD_FILE = ROOT / "data" / "tasks" / "out_of_domain" / "ood200_v3.jsonl"
DEFAULT_SPLIT_MANIFEST = ROOT / "data" / "evaluation" / "manifest_v3.json"
DEFAULT_TASKS_ROOT = ROOT / "data" / "tasks"

NORMALIZE = {
    "amz_bench_long_reviews": "chroma_long_reviews",
    "amz_bench_product_descriptions": "chroma_product_descriptions",
    "amz_bench_policy_docs": "chroma_policy_docs",
    "catalog_electronics": "catalog_{category}",
    "catalog_home_kitchen": "catalog_{category}",
    "catalog_office_products": "catalog_{category}",
    "offers_electronics": "offers_{category}",
    "offers_home_kitchen": "offers_{category}",
    "offers_office_products": "offers_{category}",
    "reviews_electronics": "reviews_{category}",
    "reviews_home_kitchen": "reviews_{category}",
    "reviews_office_products": "reviews_{category}",
}

SHORT = {
    "chroma_long_reviews": "LR",
    "chroma_product_descriptions": "PD",
    "product_master": "PM",
    "brands": "BR",
    "catalog_{category}": "CAT",
    "offers_{category}": "OFF",
    "sellers": "SEL",
    "product_aliases": "ALIAS",
    "reviews_{category}": "REV",
    "users": "USER",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _normalize_tool(tool: str, *, normalize_categories: bool = True) -> str:
    if not normalize_categories:
        return str(tool)
    return NORMALIZE.get(str(tool), str(tool))


def _chain(row: dict[str, Any], *, normalize_categories: bool = True) -> tuple[str, ...]:
    tools = row.get("tables_used")
    if not tools:
        tools = [step.get("table") for step in row.get("logic_chain", []) if isinstance(step, dict)]
    return tuple(_normalize_tool(str(tool), normalize_categories=normalize_categories) for tool in tools if tool)


def _toolset(row: dict[str, Any], *, normalize_categories: bool = True) -> frozenset[str]:
    return frozenset(_chain(row, normalize_categories=normalize_categories))


def _short_chain(chain: tuple[str, ...]) -> str:
    return " -> ".join(SHORT.get(tool, _short_exact_tool(tool)) for tool in chain)


def _short_toolset(tool_set: frozenset[str]) -> str:
    return "+".join(SHORT.get(tool, _short_exact_tool(tool)) for tool in sorted(tool_set))


def _short_exact_tool(tool: str) -> str:
    text = str(tool).replace("_{category}", "")
    exact = {
        "catalog_electronics": "CAT-E",
        "catalog_home_kitchen": "CAT-H",
        "catalog_office_products": "CAT-O",
        "offers_electronics": "OFF-E",
        "offers_home_kitchen": "OFF-H",
        "offers_office_products": "OFF-O",
        "reviews_electronics": "REV-E",
        "reviews_home_kitchen": "REV-H",
        "reviews_office_products": "REV-O",
        "amz_bench_long_reviews": "LR",
        "amz_bench_product_descriptions": "PD",
        "amz_bench_policy_docs": "POL",
        "product_master": "PM",
        "brands": "BR",
        "sellers": "SEL",
        "product_aliases": "ALIAS",
        "users": "USER",
    }
    return exact.get(text, text)


def _jaccard_distance(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    return 1.0 - (len(a & b) / len(a | b))


def _build_records(
    *,
    split_manifest: Path,
    tasks_root: Path,
    ood_file: Path,
    ood_label: str,
    normalize_categories: bool = True,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in load_fixed_split_task_rows(
        manifest_path=split_manifest,
        tasks_root=tasks_root,
    ):
        chain = _chain(row, normalize_categories=normalize_categories)
        if chain:
            records.append(
                {
                    "split": "In-domain train/test",
                    "template_id": str(row.get("template_id") or ""),
                    "chain": chain,
                    "tool_set": frozenset(chain),
                    "tool_count": len(frozenset(chain)),
                }
            )
    for row in _read_jsonl(ood_file):
        chain = _chain(row, normalize_categories=normalize_categories)
        if chain:
            records.append(
                {
                    "split": ood_label,
                    "template_id": str(row.get("template_id") or ""),
                    "chain": chain,
                    "tool_set": frozenset(chain),
                    "tool_count": len(frozenset(chain)),
                }
            )
    return records


def _plot_mds(records: list[dict[str, Any]], output_path: Path, *, ood_label: str) -> None:
    unique_sets = sorted({tuple(sorted(record["tool_set"])) for record in records})
    distances = np.zeros((len(unique_sets), len(unique_sets)), dtype=float)
    frozen_sets = [frozenset(row) for row in unique_sets]
    for i, left in enumerate(frozen_sets):
        for j, right in enumerate(frozen_sets):
            distances[i, j] = _jaccard_distance(left, right)
    coords = MDS(n_components=2, dissimilarity="precomputed", random_state=42, normalized_stress="auto").fit_transform(distances)
    coord_by_set = {unique_sets[index]: coords[index] for index in range(len(unique_sets))}

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(11.8, 8.2))
    colors = {"In-domain train/test": "#9aa7b1", ood_label: "#df7a2e"}
    markers = {"In-domain train/test": "o", ood_label: "X"}
    for split in ["In-domain train/test", ood_label]:
        points = [record for record in records if record["split"] == split]
        xy = np.asarray([coord_by_set[tuple(sorted(record["tool_set"]))] for record in points])
        sizes = [28 + 12 * max(0, record["tool_count"] - 1) for record in points]
        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            s=sizes,
            c=colors[split],
            marker=markers[split],
            alpha=0.72 if split == "In-domain train/test" else 0.9,
            edgecolors="white",
            linewidths=0.45,
            label=split,
        )

    # Label every unique tool-set point. In-domain rows often collapse to the same
    # normalized set, so labels are emitted once per unique set rather than once
    # per task row.
    label_records: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    for record in records:
        key = (record["split"], tuple(sorted(record["tool_set"])))
        if key not in label_records:
            label_records[key] = record
    for index, record in enumerate(label_records.values()):
        x, y = coord_by_set[tuple(sorted(record["tool_set"]))]
        dx = 0.006 if index % 2 == 0 else -0.006
        dy = 0.006 if (index // 2) % 2 == 0 else -0.006
        color = "#5b6570" if record["split"] == "In-domain train/test" else "#3b2a1b"
        ax.text(
            x + dx,
            y + dy,
            _short_toolset(record["tool_set"]),
            fontsize=5.2,
            color=color,
            alpha=0.72 if record["split"] == "In-domain train/test" else 0.86,
            ha="left" if dx >= 0 else "right",
            va="center",
        )

    ax.set_title(f"Tool-combination diversity: in-domain vs {ood_label}")
    ax.set_xlabel("MDS 1 from Jaccard distance over tool sets")
    ax.set_ylabel("MDS 2 from Jaccard distance over tool sets")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="best")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=260, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _plot_chain_summary(records: list[dict[str, Any]], output_path: Path, *, ood_label: str) -> None:
    ood_records = [record for record in records if record["split"] == ood_label]
    tool_counts = Counter(record["tool_count"] for record in ood_records)
    tool_usage = Counter(tool for record in ood_records for tool in record["tool_set"])
    motif_counts = Counter(
        f"{SHORT.get(record['chain'][0], record['chain'][0])} -> ... -> "
        f"{SHORT.get(record['chain'][-1], record['chain'][-1])} ({len(record['tool_set'])} tools)"
        for record in ood_records
        if record["chain"]
    )
    top_motifs = motif_counts.most_common(24)

    fig = plt.figure(figsize=(13.4, 10.0), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.85, 1.35], width_ratios=[1.0, 1.35], hspace=0.38, wspace=0.32)
    ax_count = fig.add_subplot(gs[0, 0])
    ax_usage = fig.add_subplot(gs[0, 1])
    ax_chains = fig.add_subplot(gs[1, :])

    x_counts = sorted(tool_counts)
    ax_count.bar([str(x) for x in x_counts], [tool_counts[x] for x in x_counts], color="#4a90a4")
    ax_count.set_title(f"{ood_label} required tool-count distribution")
    ax_count.set_xlabel("Required tools")
    ax_count.set_ylabel("Tasks")
    ax_count.grid(axis="y", alpha=0.22)

    usage_items = [(SHORT.get(tool, tool), count) for tool, count in tool_usage.most_common()]
    ax_usage.barh([item[0] for item in reversed(usage_items)], [item[1] for item in reversed(usage_items)], color="#d69c45")
    ax_usage.set_title(f"Tool usage across {ood_label}")
    ax_usage.set_xlabel("Number of templates")
    ax_usage.grid(axis="x", alpha=0.22)

    labels = [item[0] for item in reversed(top_motifs)]
    values = [item[1] for item in reversed(top_motifs)]
    ax_chains.barh(labels, values, color="#df7a2e")
    ax_chains.set_title(f"Most common {ood_label} entry-to-terminal chain motifs")
    ax_chains.set_xlabel("Templates")
    ax_chains.grid(axis="x", alpha=0.22)
    ax_chains.tick_params(axis="y", labelsize=8)

    fig.suptitle(f"{ood_label} chain-type summary", fontsize=15, y=0.985)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=260, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _write_summary(
    records: list[dict[str, Any]],
    output_path: Path,
    *,
    ood_label: str,
    normalized_records: list[dict[str, Any]] | None = None,
) -> None:
    ood_records = [record for record in records if record["split"] == ood_label]
    reference_records = [record for record in records if record["split"] == "In-domain train/test"]
    reference_sets = [record["tool_set"] for record in reference_records]
    nearest_distances = [
        min((_jaccard_distance(record["tool_set"], ref) for ref in reference_sets), default=0.0)
        for record in ood_records
    ]
    chain_counts = Counter(_short_chain(record["chain"]) for record in ood_records)
    exact_unique_sets = len({record["tool_set"] for record in ood_records})
    exact_unique_chains = len({record["chain"] for record in ood_records})
    normalized_lines: list[str] = []
    if normalized_records is not None:
        normalized_ood = [record for record in normalized_records if record["split"] == ood_label]
        normalized_lines = [
            f"- Unique normalized {ood_label} unordered chain shapes: `{len({record['tool_set'] for record in normalized_ood})}`",
            f"- Unique normalized {ood_label} ordered chain shapes: `{len({record['chain'] for record in normalized_ood})}`",
        ]

    lines = [
        f"# {ood_label} Chain Diversity",
        "",
        f"- {ood_label} templates/tasks: `{len(ood_records)}`",
        f"- Unique exact {ood_label} unordered tool sets: `{exact_unique_sets}`",
        f"- Unique exact {ood_label} ordered chains: `{exact_unique_chains}`",
        *normalized_lines,
        f"- In-domain train/test reference rows: `{len(reference_records)}`",
        f"- Mean nearest Jaccard distance to in-domain tool set: `{float(np.mean(nearest_distances)):.3f}`",
        f"- Median nearest Jaccard distance to in-domain tool set: `{float(np.median(nearest_distances)):.3f}`",
        "",
        f"## Most Repeated {ood_label} Chain Shapes",
        "",
        "| Count | Chain |",
        "|---:|---|",
    ]
    for chain, count in chain_counts.most_common(30):
        lines.append(f"| {count} | `{chain}` |")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot final-v3 OOD200 tool-set Jaccard/MDS diversity.")
    parser.add_argument("--ood-file", default=str(DEFAULT_OOD_FILE))
    parser.add_argument("--ood-label", default="OOD200")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--output-prefix", default="ood200")
    parser.add_argument("--split-manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    parser.add_argument("--tasks-root", default=str(DEFAULT_TASKS_ROOT))
    parser.add_argument(
        "--exact-category-tools",
        action="store_true",
        help="Do not collapse category-specific catalog/offers/reviews tools before MDS/Jaccard.",
    )
    args = parser.parse_args()

    ood_label = str(args.ood_label)
    out_dir = Path(args.out_dir).resolve()
    normalize_categories = not bool(args.exact_category_tools)
    records = _build_records(
        split_manifest=Path(args.split_manifest).resolve(),
        tasks_root=Path(args.tasks_root).resolve(),
        ood_file=Path(args.ood_file).resolve(),
        ood_label=ood_label,
        normalize_categories=normalize_categories,
    )
    if not records:
        raise RuntimeError("No task records found.")
    normalized_records = None
    if not normalize_categories:
        normalized_records = _build_records(
            split_manifest=Path(args.split_manifest).resolve(),
            tasks_root=Path(args.tasks_root).resolve(),
            ood_file=Path(args.ood_file).resolve(),
            ood_label=ood_label,
            normalize_categories=True,
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_mds(records, out_dir / f"{args.output_prefix}_toolset_jaccard_mds.png", ood_label=ood_label)
    _plot_chain_summary(records, out_dir / f"{args.output_prefix}_chain_type_summary.png", ood_label=ood_label)
    _write_summary(
        records,
        out_dir / f"{args.output_prefix}_chain_diversity_summary.md",
        ood_label=ood_label,
        normalized_records=normalized_records,
    )
    print(f"Wrote diversity plots to: {out_dir}")


if __name__ == "__main__":
    main()
