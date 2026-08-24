from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from benchmark.release_data import load_fixed_split_task_rows, release_relative
from benchmark.tasks.question_embedding_viz import _build_ollama_embedder, read_jsonl, select_question_text
from benchmark_paper.paths import RELEASE_ROOT


ROOT = RELEASE_ROOT
OUT_DIR = ROOT / "artifacts" / "figures" / "question_embedding"
IN_DOMAIN_TASK_NAMES = [
    "review_sql_hybrid_v3.jsonl",
    "product_description_search_v3.jsonl",
    "product_description_sql_hybrid_v3.jsonl",
    "review_search_v3.jsonl",
    "sql_chains_v3.jsonl",
]
DEFAULT_TASKS_ROOT = ROOT / "data" / "tasks"
DEFAULT_SPLIT_MANIFEST = ROOT / "data" / "evaluation" / "manifest_v3.json"
DEFAULT_OOD_FILE = ROOT / "data" / "tasks" / "out_of_domain" / "ood200_v3.jsonl"


@dataclass
class EmbeddingPoint:
    text: str
    split_label: str
    template_id: str


def _load_config() -> dict[str, Any]:
    config_path = ROOT / "config" / "default.yaml"
    if not config_path.exists():
        return {}
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError:
        return {}
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _split_from_template(template_id: str, *, ood_label: str) -> str:
    text = str(template_id or "").strip()
    if text.startswith(("tmh", "ood", "ext_")):
        return ood_label
    return "In-domain"


def _collect_points(
    question_field: str,
    *,
    in_domain_rows: list[dict[str, Any]],
    ood_rows: list[dict[str, Any]],
    ood_label: str,
) -> list[EmbeddingPoint]:
    points: list[EmbeddingPoint] = []
    for rows, split_label in ((in_domain_rows, "In-domain"), (ood_rows, ood_label)):
        for row in rows:
            if not isinstance(row, dict):
                continue
            text = select_question_text(row, [question_field])
            if not text:
                continue
            template_id = str(row.get("template_id") or "").strip()
            points.append(
                EmbeddingPoint(
                    text=text,
                    split_label=split_label,
                    template_id=template_id,
                )
            )
    return points


def _embed_texts(texts: list[str], model: str) -> np.ndarray:
    config = _load_config()
    embedder = _build_ollama_embedder(
        config=config,
        embedding_model=model,
        base_url=None,
        timeout_seconds=None,
        max_batch_size=None,
    )
    vectors = embedder.embed_documents(texts)
    matrix = np.asarray(vectors, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise RuntimeError("Unexpected embedding matrix shape.")
    return matrix


def _pretty_template_label(template_id: str) -> str:
    text = str(template_id or "").strip()
    if not text:
        return text

    parts = text.split("_")
    if text.startswith("sa_") and len(parts) >= 2:
        return f"Single Tool {parts[1]}"
    if text.startswith("mh") and len(parts) >= 2 and text[2:3].isdigit():
        return f"Multi-Hop {parts[0][2:]}.{parts[1]}"
    if text.startswith("cr_mh") and len(parts) >= 2:
        return f"Long Review Multi-Hop {parts[1][2:]}.{parts[2]}" if len(parts) >= 3 else f"Long Review Multi-Hop {parts[1][2:]}"
    if text.startswith("cr_pd_mh") and len(parts) >= 3:
        return f"Product Description Multi-Hop {parts[2][2:]}.{parts[3]}" if len(parts) >= 4 else f"Product Description Multi-Hop {parts[2][2:]}"
    if text.startswith("cr_pd_") and len(parts) >= 3:
        return f"Product Description {parts[2]}"
    if text.startswith("cr_rv_") and len(parts) >= 3:
        return f"Customer Review {parts[2]}"
    return text.replace("_", " ")


def _plot_side_by_side(
    *,
    left_points: list[EmbeddingPoint],
    right_points: list[EmbeddingPoint],
    left_coords: np.ndarray,
    right_coords: np.ndarray,
    output_path: Path,
    summary_path: Path,
    model_name: str,
    task_files: list[Path],
    split_manifest: Path,
    in_domain_count: int,
    ood_count: int,
    ood_label: str,
) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    in_domain_templates = sorted(
        {
            point.template_id
            for point in [*left_points, *right_points]
            if point.template_id and point.split_label == "In-domain"
        }
    )
    cmap = plt.get_cmap("gist_ncar", max(1, len(in_domain_templates)))
    palette = {template_id: cmap(index) for index, template_id in enumerate(in_domain_templates)}
    ood_color = "#222222"
    marker_map = {"In-domain": "o", ood_label: "X"}

    fig = plt.figure(figsize=(13.4, 10.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.3], hspace=0.1, wspace=0.18)
    axes_flat = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    legend_ax = fig.add_subplot(gs[1, :])
    legend_ax.axis("off")

    for axis, title, points, coords in [
        (axes_flat[0], "Original questions (PCA)", left_points, left_coords),
        (axes_flat[1], "Question variants (PCA)", right_points, right_coords),
    ]:
        for template_id in in_domain_templates:
            indices = [
                index
                for index, point in enumerate(points)
                if point.template_id == template_id and point.split_label == "In-domain"
            ]
            if indices:
                axis.scatter(
                    coords[indices, 0],
                    coords[indices, 1],
                    s=28,
                    alpha=0.78,
                    color=palette.get(template_id, "#8172B2"),
                    marker=marker_map["In-domain"],
                    edgecolors="white",
                    linewidths=0.25,
                )

        ood_indices = [index for index, point in enumerate(points) if point.split_label == ood_label]
        if ood_indices:
            axis.scatter(
                coords[ood_indices, 0],
                coords[ood_indices, 1],
                s=62,
                alpha=0.9,
                color=ood_color,
                marker=marker_map[ood_label],
                edgecolors="white",
                linewidths=0.35,
            )

        axis.set_title(title)
        axis.set_xlabel("PCA 1")
        axis.set_ylabel("PCA 2")
        axis.grid(alpha=0.22)

    # Both panels are coordinates from one jointly fitted PCA model. Keep the
    # same limits so spatial differences between question forms are visually
    # meaningful rather than an artefact of independently scaled axes.
    all_coords = np.vstack([left_coords, right_coords])
    x_min, x_max = float(all_coords[:, 0].min()), float(all_coords[:, 0].max())
    y_min, y_max = float(all_coords[:, 1].min()), float(all_coords[:, 1].max())
    x_margin = max((x_max - x_min) * 0.04, 1e-6)
    y_margin = max((y_max - y_min) * 0.04, 1e-6)
    for axis in axes_flat:
        axis.set_xlim(x_min - x_margin, x_max + x_margin)
        axis.set_ylim(y_min - y_margin, y_max + y_margin)

    legend_handles = []
    legend_labels = []
    for template_id in in_domain_templates:
        handle = plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=6.5,
            markerfacecolor=palette[template_id],
            markeredgecolor="white",
            markeredgewidth=0.4,
        )
        legend_handles.append(handle)
        legend_labels.append(_pretty_template_label(template_id))
    legend_handles.append(
        plt.Line2D(
            [0],
            [0],
            marker="X",
            linestyle="",
            markersize=7.5,
            markerfacecolor=ood_color,
            markeredgecolor="white",
            markeredgewidth=0.4,
            color=ood_color,
        )
    )
    legend_labels.append(f"Strict {ood_label}")

    legend_columns = min(6, max(3, ceil(len(legend_labels) / 8)))
    legend_ax.legend(
        legend_handles,
        legend_labels,
        loc="center",
        frameon=False,
        fontsize=8.5,
        ncol=legend_columns,
        columnspacing=1.2,
        handletextpad=0.45,
    )

    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.06)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=260, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    summary = {
        "embedding_model": model_name,
        "projection_fit": "joint_question_and_variant_embeddings",
        "source_files": [release_relative(path, ROOT) for path in task_files],
        "fixed_split_manifest": release_relative(split_manifest, ROOT),
        "fixed_in_domain_points": in_domain_count,
        "ood_points": ood_count,
        "question_points": len(left_points),
        "variant_points": len(right_points),
        "included_strict_ood_label": ood_label,
        "template_counts_question": _count_templates(left_points),
        "template_counts_variant": _count_templates(right_points),
        "template_palette": {
            **{template_id: _rgba_to_hex(palette[template_id]) for template_id in in_domain_templates},
            f"Strict {ood_label}": ood_color,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _count_templates(points: list[EmbeddingPoint]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for point in points:
        key = f"{point.template_id} [{point.split_label}]"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _rgba_to_hex(color: Any) -> str:
    r, g, b = color[:3]
    return "#{:02x}{:02x}{:02x}".format(int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Create side-by-side PCA plots for question and question-variant embeddings.")
    parser.add_argument("--ood-file", default=str(DEFAULT_OOD_FILE))
    parser.add_argument("--ood-label", default="OOD200")
    parser.add_argument("--output-stem", default="question_variant_pca_side_by_side_ood200")
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    parser.add_argument("--split-manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    parser.add_argument("--tasks-root", default=str(DEFAULT_TASKS_ROOT))
    args = parser.parse_args()

    tasks_root = Path(args.tasks_root).resolve()
    in_domain_task_files = [tasks_root / name for name in IN_DOMAIN_TASK_NAMES]
    ood_file = Path(args.ood_file).resolve()
    task_files = [*in_domain_task_files, ood_file]
    ood_label = str(args.ood_label)
    split_manifest = Path(args.split_manifest).resolve()
    in_domain_rows = load_fixed_split_task_rows(
        manifest_path=split_manifest,
        tasks_root=tasks_root,
    )
    ood_rows = read_jsonl(ood_file)
    question_points = _collect_points(
        "question",
        in_domain_rows=in_domain_rows,
        ood_rows=ood_rows,
        ood_label=ood_label,
    )
    variant_points = _collect_points(
        "question_variant",
        in_domain_rows=in_domain_rows,
        ood_rows=ood_rows,
        ood_label=ood_label,
    )
    if len(question_points) < 2 or len(variant_points) < 2:
        raise RuntimeError("Need at least two points for each view.")

    model_name = "all-minilm:l12-v2"
    question_matrix = _embed_texts([point.text for point in question_points], model_name)
    variant_matrix = _embed_texts([point.text for point in variant_points], model_name)

    # Fit one projection over both forms so the panels share a coordinate
    # system. Fitting two independent PCAs would make cross-panel comparisons
    # of clusters or occupied regions invalid.
    joint_matrix = np.vstack([question_matrix, variant_matrix])
    joint_coords = PCA(n_components=2).fit_transform(joint_matrix)
    question_coords = joint_coords[: len(question_points)]
    variant_coords = joint_coords[len(question_points) :]

    output_dir = Path(args.output_dir).resolve()
    output_path = output_dir / f"{args.output_stem}.png"
    summary_path = output_dir / f"{args.output_stem}_summary.json"
    _plot_side_by_side(
        left_points=question_points,
        right_points=variant_points,
        left_coords=question_coords,
        right_coords=variant_coords,
        output_path=output_path,
        summary_path=summary_path,
        model_name=model_name,
        task_files=task_files,
        split_manifest=split_manifest,
        in_domain_count=len(in_domain_rows),
        ood_count=len(ood_rows),
        ood_label=ood_label,
    )
    print(f"Wrote PCA comparison to: {output_path}")
    print(f"Wrote PCA comparison summary to: {summary_path}")


if __name__ == "__main__":
    main()
