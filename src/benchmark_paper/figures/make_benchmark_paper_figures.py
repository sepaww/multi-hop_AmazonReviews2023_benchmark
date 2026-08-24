from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from benchmark.release_data import load_fixed_split_task_rows
from benchmark_paper.paths import RELEASE_ROOT


ROOT = RELEASE_ROOT
DEFAULT_SPLIT_MANIFEST = ROOT / "data" / "evaluation" / "manifest_v3.json"
DEFAULT_TASKS_ROOT = ROOT / "data" / "tasks"
DEFAULT_OOD_PATH = ROOT / "data" / "tasks" / "out_of_domain" / "ood200_v3.jsonl"
DEFAULT_TOOL_SPECS = ROOT / "src" / "benchmark" / "tools" / "tool_specs.json"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts" / "figures" / "appendix"

OOD_TASK_FILE = ROOT / "data" / "tasks" / "out_of_domain" / "ood200_v3.jsonl"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 11,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        }
    )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _load_tool_specs(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        maybe = payload.get("tools") or payload.get("descriptors") or []
        return [row for row in maybe if isinstance(row, dict)]
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    return []


def _template_family(template_id: str) -> str:
    text = str(template_id or "").strip()
    return re.sub(r"_\d+$", "", text)


def _template_bucket(template_id: str) -> str:
    text = str(template_id or "").strip()
    if text.startswith("sa_"):
        return "Single-answer"
    if text.startswith("mh"):
        return "Multi-hop"
    if text.startswith("cr_"):
        return "Chroma / Hybrid"
    if text.startswith("ext_auto_"):
        return "OOD auto-derived"
    if text.startswith(("ext_mh_", "ext_cr_")):
        return "OOD curated extensions"
    if text.startswith("ood2_"):
        return "OOD electronics"
    if text.startswith("ood_ne_"):
        return "OOD non-electronics"
    if text.startswith("tmh"):
        return "True OOD multi-hop"
    return "Other"


def _sort_template_ids(template_id: str) -> tuple[int, str]:
    text = str(template_id or "").strip()
    if text.startswith("sa_"):
        return (0, text)
    if text.startswith("mh"):
        return (1, text)
    if text.startswith("cr_"):
        return (2, text)
    if text.startswith("tmh"):
        return (3, text)
    return (4, text)


def _split_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    template_counts = Counter(row["template_id"] for row in rows if row.get("template_id"))
    group_counts = Counter(row["group"] for row in rows if row.get("group"))
    category_counts = Counter(row["category_code"] for row in rows if row.get("category_code"))
    return {
        "task_count": len(rows),
        "template_count": len(template_counts),
        "template_counts": dict(sorted(template_counts.items(), key=lambda item: _sort_template_ids(item[0]))),
        "group_counts": dict(sorted(group_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
    }


def _task_tool_count(row: dict[str, Any]) -> int:
    tables_used = row.get("tables_used")
    if isinstance(tables_used, list) and tables_used:
        return len([value for value in tables_used if str(value).strip()])
    logic_chain = row.get("logic_chain")
    if isinstance(logic_chain, list) and logic_chain:
        tables = {
            str(step.get("table") or "").strip()
            for step in logic_chain
            if isinstance(step, dict) and str(step.get("table") or "").strip()
        }
        if tables:
            return len(tables)
    hop_count = row.get("hop_count")
    if isinstance(hop_count, int):
        return max(1, hop_count + 1)
    return 0


def _task_family_label(template_id: str) -> str:
    text = str(template_id or "").strip()
    if text.startswith("sa_"):
        return "Single-answer SQL"
    if text.startswith("mh"):
        return "Standard SQL multi-hop"
    if text == "cr_pd_01":
        return "Description search only"
    if text == "cr_rv_01":
        return "Review search only"
    if text.startswith("cr_pd_mh"):
        return "Description search + multi-hop"
    if text.startswith("cr_mh"):
        return "Review search + multi-hop"
    if text.startswith("ext_auto_"):
        return "OOD auto-derived"
    if text.startswith(("ext_mh_", "ext_cr_")):
        return "OOD curated extensions"
    if text.startswith("ood2_"):
        return "OOD electronics"
    if text.startswith("ood_ne_"):
        return "OOD non-electronics"
    if text.startswith("tmh"):
        return "Strict OOD multi-hop"
    return "Other"


def _ood_template_cohort(template_id: str) -> str:
    text = str(template_id or "").strip()
    if text.startswith("ext_auto_"):
        return "ext_auto"
    if text.startswith("ext_cr_"):
        return "ext_cr"
    if text.startswith("ext_mh_"):
        return "ext_mh"
    if text.startswith("ood2_"):
        return "ood2"
    if text.startswith("ood_ne_hk_"):
        return "ood_ne_hk"
    if text.startswith("ood_ne_op_"):
        return "ood_ne_op"
    if text.startswith("tmh3_"):
        return "tmh3"
    if text.startswith("tmh4_"):
        return "tmh4"
    if text.startswith("tmh5_"):
        return "tmh5"
    return text


def _task_rows_with_metadata(
    in_domain_rows: list[dict[str, Any]],
    ood_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source_rows, split_name in (
        (in_domain_rows, "In-domain fixed split"),
        (ood_rows, "OOD test"),
    ):
        for row in source_rows:
            template_id = str(row.get("template_id") or "").strip()
            category_code = str(row.get("category_code") or "").strip() or "cross_domain"
            tables_used = row.get("tables_used") if isinstance(row.get("tables_used"), list) else []
            logic_chain = row.get("logic_chain") if isinstance(row.get("logic_chain"), list) else []
            tool_names = {str(value).strip() for value in tables_used if str(value).strip()}
            if not tool_names:
                tool_names = {
                    str(step.get("table") or "").strip()
                    for step in logic_chain
                    if isinstance(step, dict) and str(step.get("table") or "").strip()
                }
            has_chroma = any("amz_bench" in name for name in tool_names)
            split_bucket = split_name
            if split_name == "OOD test":
                split_bucket = "OOD with Chroma" if has_chroma else "OOD pure SQL"
            family_label = _task_family_label(template_id)
            if split_name == "OOD test":
                family_label = split_bucket
            rows.append(
                {
                    "template_id": template_id,
                    "title": str(row.get("title") or "").strip(),
                    "category_code": category_code,
                    "tool_count": _task_tool_count(row),
                    "family_label": family_label,
                    "split_label": split_bucket,
                }
            )
    return rows


def _plot_tool_count_distribution(task_rows: list[dict[str, Any]], output_dir: Path) -> None:
    valid_rows = [row for row in task_rows if int(row.get("tool_count") or 0) > 0]
    tool_counts = sorted({int(row["tool_count"]) for row in valid_rows})
    x = np.arange(len(tool_counts))

    domain_order = ["electronics", "home_kitchen", "office_products", "unlabeled"]
    domain_labels = {
        "electronics": "Electronics",
        "home_kitchen": "Home & Kitchen",
        "office_products": "Office Products",
        "unlabeled": "Unlabeled in logs",
    }
    domain_colors = {
        "electronics": "#355c7d",
        "home_kitchen": "#6c5b7b",
        "office_products": "#c06c84",
        "unlabeled": "#8c8c8c",
    }

    family_order = [
        "Single-answer SQL",
        "Standard SQL multi-hop",
        "Description search only",
        "Review search only",
        "Description search + multi-hop",
        "Review search + multi-hop",
        "OOD pure SQL",
        "OOD with Chroma",
    ]
    family_colors = {
        "Single-answer SQL": "#4f81bd",
        "Standard SQL multi-hop": "#62b5a6",
        "Description search only": "#f1c453",
        "Review search only": "#e7982c",
        "Description search + multi-hop": "#d67c49",
        "Review search + multi-hop": "#b95d48",
        "OOD pure SQL": "#c46339",
        "OOD with Chroma": "#8b5fbf",
    }

    split_order = ["In-domain fixed split", "OOD pure SQL", "OOD with Chroma"]
    split_colors = {
        "In-domain fixed split": "#2f7d6d",
        "OOD pure SQL": "#c46339",
        "OOD with Chroma": "#8b5fbf",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    ax_total, ax_domain, ax_family, ax_templates = axes.flatten()

    total_counts = [sum(1 for row in valid_rows if int(row["tool_count"]) == tool_count) for tool_count in tool_counts]
    bars = ax_total.bar(x, total_counts, color="#355c7d", width=0.64)
    _add_value_labels(ax_total, list(bars))
    ax_total.set_xticks(x, [str(value) for value in tool_counts])
    ax_total.set_xlabel("Required tools per task")
    ax_total.set_ylabel("Task count")
    ax_total.set_title("Overall tool-count distribution")
    ax_total.grid(axis="y", alpha=0.25)

    bottoms = np.zeros(len(tool_counts), dtype=float)
    for key in domain_order:
        values = np.array(
            [
                sum(
                    1
                    for row in valid_rows
                    if int(row["tool_count"]) == tool_count and row["category_code"] == key
                )
                for tool_count in tool_counts
            ],
            dtype=float,
        )
        ax_domain.bar(
            x,
            values,
            bottom=bottoms,
            color=domain_colors[key],
            width=0.64,
            label=domain_labels[key],
        )
        bottoms += values
    ax_domain.set_xticks(x, [str(value) for value in tool_counts])
    ax_domain.set_xlabel("Required tools per task")
    ax_domain.set_ylabel("Task count")
    ax_domain.set_title("Tool-count distribution by product domain")
    ax_domain.grid(axis="y", alpha=0.25)
    ax_domain.legend(
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        frameon=False,
        borderaxespad=0.0,
    )

    bottoms = np.zeros(len(tool_counts), dtype=float)
    for key in family_order:
        values = np.array(
            [
                sum(
                    1
                    for row in valid_rows
                    if int(row["tool_count"]) == tool_count and row["family_label"] == key
                )
                for tool_count in tool_counts
            ],
            dtype=float,
        )
        ax_family.bar(
            x,
            values,
            bottom=bottoms,
            color=family_colors[key],
            width=0.64,
            label=key,
        )
        bottoms += values
    ax_family.set_xticks(x, [str(value) for value in tool_counts])
    ax_family.set_xlabel("Required tools per task")
    ax_family.set_ylabel("Task count")
    ax_family.set_title("Tool-count distribution by task family")
    ax_family.grid(axis="y", alpha=0.25)
    ax_family.legend(
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        frameon=False,
        borderaxespad=0.0,
        fontsize=9,
    )

    split_template_counts: dict[str, Counter[int]] = {}
    for split_label in split_order:
        split_rows = [row for row in valid_rows if row["split_label"] == split_label]
        template_tool_map = {
            row["template_id"]: int(row["tool_count"])
            for row in split_rows
            if row["template_id"]
        }
        split_template_counts[split_label] = Counter(template_tool_map.values())
    bottoms = np.zeros(len(tool_counts), dtype=float)
    for split_label in split_order:
        values = np.array([split_template_counts[split_label].get(tool_count, 0) for tool_count in tool_counts], dtype=float)
        ax_templates.bar(
            x,
            values,
            bottom=bottoms,
            color=split_colors[split_label],
            width=0.64,
            label=split_label,
        )
        bottoms += values
    ax_templates.set_xticks(x, [str(value) for value in tool_counts])
    ax_templates.set_xlabel("Required tools per template")
    ax_templates.set_ylabel("Unique template count")
    ax_templates.set_title("Template coverage by required tool count")
    ax_templates.grid(axis="y", alpha=0.25)
    ax_templates.legend(
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        frameon=False,
        borderaxespad=0.0,
    )

    fig.suptitle("How required tool counts are distributed across tasks", fontsize=18, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    _save_figure(fig, output_dir, "benchmark_tool_count_distribution")


def _add_value_labels(ax: Any, bars: list[Any], *, fmt: str = "{:.0f}", dy: float = 3.0) -> None:
    for bar in bars:
        height = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + dy,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=10,
            color="#222222",
        )


def _save_figure(fig: Any, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=320, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def _plot_split_overview(split_summaries: dict[str, dict[str, Any]], output_dir: Path) -> None:
    split_order = ["train", "test", "test_ood"]
    split_labels = ["Train", "Test", "OOD test"]
    split_colors = ["#1f3c88", "#2f7d6d", "#c46339"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax_tasks, ax_templates, ax_groups, ax_categories = axes.flatten()

    task_values = [split_summaries[name]["task_count"] for name in split_order]
    template_values = [split_summaries[name]["template_count"] for name in split_order]

    bars = ax_tasks.bar(split_labels, task_values, color=split_colors, width=0.62)
    _add_value_labels(ax_tasks, list(bars))
    ax_tasks.set_title("Tasks per split")
    ax_tasks.set_ylabel("Task count")
    ax_tasks.grid(axis="y", alpha=0.25)

    bars = ax_templates.bar(split_labels, template_values, color=split_colors, width=0.62)
    _add_value_labels(ax_templates, list(bars))
    ax_templates.set_title("Unique templates per split")
    ax_templates.set_ylabel("Template count")
    ax_templates.grid(axis="y", alpha=0.25)

    group_order = [
        "single_answer",
        "multi_hop",
        "chroma_single_hop",
        "ood_50",
        "ood_non_electronics_100",
    ]
    group_labels = {
        "single_answer": "Single-answer",
        "multi_hop": "Multi-hop",
        "chroma_single_hop": "Chroma single-hop",
        "ood_50": "OOD200 electronics",
        "ood_non_electronics_100": "OOD200 non-electronics",
    }
    group_colors = {
        "single_answer": "#5b8ff9",
        "multi_hop": "#61d9a7",
        "chroma_single_hop": "#f6bd16",
        "ood_50": "#e8684a",
        "ood_non_electronics_100": "#9b5bc0",
    }
    bottoms = np.zeros(len(split_order), dtype=float)
    x = np.arange(len(split_order))
    for key in group_order:
        values = np.array([split_summaries[name]["group_counts"].get(key, 0) for name in split_order], dtype=float)
        ax_groups.bar(x, values, bottom=bottoms, color=group_colors[key], width=0.62, label=group_labels[key])
        bottoms += values
    ax_groups.set_xticks(x, split_labels)
    ax_groups.set_title("Task-group composition")
    ax_groups.set_ylabel("Task count")
    ax_groups.grid(axis="y", alpha=0.25)
    ax_groups.legend(loc="upper right", frameon=False)

    category_order = ["electronics", "home_kitchen", "office_products", "unlabeled"]
    category_labels = {
        "electronics": "Electronics",
        "home_kitchen": "Home & Kitchen",
        "office_products": "Office Products",
        "unlabeled": "Unlabeled in logs",
    }
    category_colors = {
        "electronics": "#355c7d",
        "home_kitchen": "#6c5b7b",
        "office_products": "#c06c84",
        "unlabeled": "#b8b8b8",
    }
    bottoms = np.zeros(len(split_order), dtype=float)
    for key in category_order:
        values = np.array([split_summaries[name]["category_counts"].get(key, 0) for name in split_order], dtype=float)
        ax_categories.bar(x, values, bottom=bottoms, color=category_colors[key], width=0.62, label=category_labels[key])
        bottoms += values
    ax_categories.set_xticks(x, split_labels)
    ax_categories.set_title("Category composition")
    ax_categories.set_ylabel("Task count")
    ax_categories.grid(axis="y", alpha=0.25)
    ax_categories.legend(loc="upper right", frameon=False)

    fig.suptitle("Benchmark split overview", fontsize=18, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_figure(fig, output_dir, "benchmark_split_overview")


def _plot_tool_inventory(tool_rows: list[dict[str, Any]], output_dir: Path) -> None:
    source_counter = Counter()
    backend_counter = Counter()
    source_backend: dict[str, str] = {}
    for row in tool_rows:
        source = str(row.get("source_name") or "unknown").strip()
        backend = str(row.get("backend") or "unknown").strip().lower()
        source_counter[source] += 1
        backend_counter[backend] += 1
        source_backend[source] = backend

    ordered_sources = sorted(source_counter.keys(), key=lambda item: (-source_counter[item], item))
    backend_palette = {
        "sql": "#2f5aa8",
        "chroma": "#d97a2b",
        "unknown": "#808080",
    }
    colors = [backend_palette.get(source_backend[source], "#808080") for source in ordered_sources]

    fig = plt.figure(figsize=(15, 8), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1.0], wspace=0.18)
    ax_main = fig.add_subplot(gs[0, 0])
    ax_side = fig.add_subplot(gs[0, 1])

    y = np.arange(len(ordered_sources))
    values = [source_counter[source] for source in ordered_sources]
    ax_main.barh(y, values, color=colors, height=0.68)
    ax_main.set_yticks(y, [source.replace("_", " ") for source in ordered_sources])
    ax_main.invert_yaxis()
    ax_main.set_xlabel("Number of tools")
    ax_main.set_title("Tool inventory by source family")
    ax_main.grid(axis="x", alpha=0.25)
    for y_pos, value in zip(y, values):
        ax_main.text(value + 0.08, y_pos, str(value), va="center", ha="left", fontsize=10)

    ax_side.axis("off")
    total_tools = sum(source_counter.values())
    ax_side.text(0.0, 0.88, "Canonical tools", fontsize=13, color="#444444", transform=ax_side.transAxes)
    ax_side.text(0.0, 0.72, f"{total_tools}", fontsize=34, fontweight="bold", color="#111111", transform=ax_side.transAxes)
    ax_side.text(0.0, 0.53, "Backends", fontsize=13, color="#444444", transform=ax_side.transAxes)

    y0 = 0.40
    for index, backend in enumerate(sorted(backend_counter.keys())):
        ax_side.add_patch(
            plt.Rectangle(
                (0.0, y0 - index * 0.12),
                0.06,
                0.06,
                color=backend_palette.get(backend, "#808080"),
                transform=ax_side.transAxes,
                clip_on=False,
            )
        )
        ax_side.text(
            0.09,
            y0 + 0.01 - index * 0.12,
            f"{backend.upper()}: {backend_counter[backend]}",
            fontsize=12,
            color="#222222",
            transform=ax_side.transAxes,
        )

    _save_figure(fig, output_dir, "benchmark_tool_inventory")


def _tools_for_task(row: dict[str, Any], source_to_tool: dict[str, str]) -> list[str]:
    raw_values: list[Any] = []
    tables_used = row.get("tables_used")
    if isinstance(tables_used, list):
        raw_values.extend(tables_used)
    if not raw_values:
        chain = row.get("logic_chain")
        if isinstance(chain, list):
            raw_values.extend(
                step.get("table")
                for step in chain
                if isinstance(step, dict) and str(step.get("table") or "").strip()
            )

    tools: list[str] = []
    seen: set[str] = set()
    for value in raw_values:
        text = str(value or "").strip()
        if not text:
            continue
        tool_name = source_to_tool.get(text, text)
        if tool_name not in seen:
            seen.add(tool_name)
            tools.append(tool_name)
    return tools


def _plot_tool_usage_distribution(
    tool_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    ood_rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    source_to_tool = {
        str(row.get("source_name") or "").strip(): str(row.get("tool_name") or "").strip()
        for row in tool_rows
        if str(row.get("source_name") or "").strip() and str(row.get("tool_name") or "").strip()
    }
    tool_names = [str(row.get("tool_name") or "").strip() for row in tool_rows if str(row.get("tool_name") or "").strip()]
    split_rows = {
        "Train": train_rows,
        "Test": test_rows,
        "OOD200": ood_rows,
    }
    split_colors = {
        "Train": "#1f3c88",
        "Test": "#2f7d6d",
        "OOD200": "#c46339",
    }

    counts_by_split: dict[str, Counter[str]] = {}
    total_counts = Counter()
    for split_name, rows in split_rows.items():
        counter: Counter[str] = Counter()
        for row in rows:
            for tool_name in _tools_for_task(row, source_to_tool):
                counter[tool_name] += 1
                total_counts[tool_name] += 1
        counts_by_split[split_name] = counter

    ordered_tools = sorted(tool_names, key=lambda name: (-total_counts.get(name, 0), name))
    y = np.arange(len(ordered_tools))

    fig, ax = plt.subplots(figsize=(15, 10))
    left = np.zeros(len(ordered_tools), dtype=float)
    for split_name in ["Train", "Test", "OOD200"]:
        values = np.array([counts_by_split[split_name].get(tool_name, 0) for tool_name in ordered_tools], dtype=float)
        ax.barh(
            y,
            values,
            left=left,
            height=0.68,
            color=split_colors[split_name],
            label=split_name,
        )
        left += values

    ax.set_yticks(y, [tool_name.replace("_", " ") for tool_name in ordered_tools])
    ax.invert_yaxis()
    ax.set_xlabel("Task instances containing tool")
    ax.set_title("Gold-tool usage by split")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=False)
    for y_pos, total in zip(y, left):
        ax.text(total + 2.0, y_pos, str(int(total)), va="center", ha="left", fontsize=9)

    fig.tight_layout()
    _save_figure(fig, output_dir, "benchmark_tool_usage_distribution")


def _canonical_handoff_field(field_name: str) -> str:
    text = str(field_name or "").strip().lower()
    aliases = {
        "source_product_id": "product_id",
        "target_product_id": "product_id",
        "asin": "product_id",
        "source_user_id": "user_id",
        "target_user_id": "user_id",
        "source_seller_id": "seller_id",
        "target_seller_id": "seller_id",
        "source_brand_id": "brand_id",
        "target_brand_id": "brand_id",
    }
    return aliases.get(text, text)


def _flatten_handoff_values(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, dict):
        flattened: set[str] = set()
        for child in value.values():
            flattened.update(_flatten_handoff_values(child))
        return flattened
    if isinstance(value, (list, tuple, set)):
        flattened = set()
        for child in value:
            flattened.update(_flatten_handoff_values(child))
        return flattened
    text = str(value).strip()
    return {text} if text else set()


def _handoff_labels(left_step: dict[str, Any], right_step: dict[str, Any]) -> list[str]:
    outputs = left_step.get("outputs")
    inputs = right_step.get("inputs")
    if not isinstance(outputs, dict) or not isinstance(inputs, dict):
        return []

    labels: set[str] = set()
    for output_name, output_value in outputs.items():
        output_values = _flatten_handoff_values(output_value)
        if not output_values:
            continue
        for input_name, input_value in inputs.items():
            input_values = _flatten_handoff_values(input_value)
            if not input_values or output_values.isdisjoint(input_values):
                continue
            output_label = _canonical_handoff_field(str(output_name))
            input_label = _canonical_handoff_field(str(input_name))
            labels.add(output_label if output_label == input_label else f"{output_label} -> {input_label}")
    return sorted(labels)


def _short_tool_label(tool_name: str) -> str:
    text = str(tool_name or "").strip()
    if text.startswith("chroma_") and text.endswith("_search"):
        source = text[len("chroma_") : -len("_search")]
        source = source.removeprefix("amz_bench_")
        return "\n".join([*source.split("_"), "search"])
    if text.startswith("sql_") and text.endswith("_lookup"):
        return "\n".join([*text[len("sql_") : -len("_lookup")].split("_"), "lookup"])
    return text.replace("_", " ")


def _tool_graph_positions(tool_names: list[str]) -> dict[str, tuple[float, float]]:
    positions = {
        "chroma_amz_bench_faq_general_search": (-4.5, 3.6),
        "chroma_amz_bench_marketing_blurbs_search": (-4.5, 2.8),
        "chroma_amz_bench_long_reviews_search": (-4.5, 1.5),
        "chroma_amz_bench_product_descriptions_search": (-4.5, -0.2),
        "chroma_amz_bench_policy_docs_search": (-4.5, -2.1),
        "chroma_amz_bench_promo_blog_posts_search": (-4.5, -2.9),
        "sql_users_lookup": (-2.5, 2.4),
        "sql_sellers_lookup": (-2.5, 0.3),
        "sql_product_aliases_lookup": (-2.5, -1.8),
        "sql_reviews_electronics_lookup": (-0.4, 3.0),
        "sql_reviews_home_kitchen_lookup": (-0.4, 2.0),
        "sql_reviews_office_products_lookup": (-0.4, 1.0),
        "sql_offers_electronics_lookup": (-0.4, -0.2),
        "sql_offers_home_kitchen_lookup": (-0.4, -1.2),
        "sql_offers_office_products_lookup": (-0.4, -2.2),
        "sql_product_master_lookup": (2.0, 0.5),
        "sql_brands_lookup": (4.2, 2.4),
        "sql_catalog_electronics_lookup": (4.2, 0.4),
        "sql_catalog_home_kitchen_lookup": (4.2, -0.7),
        "sql_catalog_office_products_lookup": (4.2, -1.8),
    }
    return {tool_name: positions.get(tool_name, (0.0, 0.0)) for tool_name in tool_names}


def _build_tool_interaction_graph_data(
    tool_rows: list[dict[str, Any]],
    task_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    source_to_tool = {
        str(row.get("source_name") or "").strip(): str(row.get("tool_name") or "").strip()
        for row in tool_rows
        if str(row.get("source_name") or "").strip() and str(row.get("tool_name") or "").strip()
    }
    edge_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in task_rows:
        chain = row.get("logic_chain")
        if not isinstance(chain, list):
            continue
        template_id = str(row.get("template_id") or "").strip()
        instance_id = str(row.get("instance_id") or "").strip()
        for left_step, right_step in zip(chain, chain[1:]):
            if not isinstance(left_step, dict) or not isinstance(right_step, dict):
                continue
            source_tool = source_to_tool.get(str(left_step.get("table") or "").strip())
            target_tool = source_to_tool.get(str(right_step.get("table") or "").strip())
            if not source_tool or not target_tool or source_tool == target_tool:
                continue
            labels = _handoff_labels(left_step, right_step)
            if not labels:
                continue
            edge = edge_map.setdefault(
                (source_tool, target_tool),
                {
                    "source_tool": source_tool,
                    "target_tool": target_tool,
                    "question_count": 0,
                    "split_counts": Counter(),
                    "templates": set(),
                    "instance_ids": [],
                    "handoff_counts": Counter(),
                },
            )
            edge["question_count"] += 1
            split_label = str(row.get("split_label") or "").strip().lower()
            if split_label in {"train", "training"}:
                edge["split_counts"]["train"] += 1
            elif "ood" in split_label or "out" in split_label:
                edge["split_counts"]["ood"] += 1
            else:
                edge["split_counts"]["other"] += 1
            if template_id:
                edge["templates"].add(template_id)
            if instance_id:
                edge["instance_ids"].append(instance_id)
            edge["handoff_counts"].update(labels)

    edges: list[dict[str, Any]] = []
    for edge in edge_map.values():
        split_counts = Counter(edge.get("split_counts") or {})
        edge_status = "train" if split_counts.get("train", 0) > 0 else "ood_only"
        edges.append(
            {
                "source_tool": edge["source_tool"],
                "target_tool": edge["target_tool"],
                "question_count": edge["question_count"],
                "edge_status": edge_status,
                "split_counts": dict(sorted(split_counts.items())),
                "templates": sorted(edge["templates"]),
                "instance_ids": sorted(edge["instance_ids"]),
                "handoff_counts": dict(sorted(edge["handoff_counts"].items())),
            }
        )
    nodes = [
        {
            "tool_name": str(row.get("tool_name") or "").strip(),
            "source_name": str(row.get("source_name") or "").strip(),
            "backend": str(row.get("backend") or "unknown").strip().lower(),
            "category_code": row.get("category_code"),
        }
        for row in tool_rows
        if str(row.get("tool_name") or "").strip()
    ]
    return {
        "nodes": sorted(nodes, key=lambda item: item["tool_name"]),
        "edges": sorted(edges, key=lambda item: (item["source_tool"], item["target_tool"])),
    }


def _plot_tool_interaction_graph(
    tool_rows: list[dict[str, Any]],
    task_rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    import networkx as nx
    from matplotlib.lines import Line2D

    graph_data = _build_tool_interaction_graph_data(tool_rows, task_rows)
    graph = nx.DiGraph()
    for node in graph_data["nodes"]:
        graph.add_node(node["tool_name"], **node)
    for edge in graph_data["edges"]:
        graph.add_edge(edge["source_tool"], edge["target_tool"], **edge)

    connected_nodes = {node for edge in graph.edges for node in edge}
    positions = _tool_graph_positions(list(graph.nodes))
    backend_colors = {"sql": "#2f5aa8", "chroma": "#d97a2b", "unknown": "#808080"}
    node_colors = [backend_colors.get(graph.nodes[node].get("backend", "unknown"), "#808080") for node in graph.nodes]
    node_alpha = [0.96 if node in connected_nodes else 0.5 for node in graph.nodes]
    edge_counts = [int(graph.edges[edge].get("question_count") or 1) for edge in graph.edges]
    edge_widths = [1.0 + math.log2(1 + count) * 0.65 for count in edge_counts]
    edge_palette = {
        "train": "#2f8f5b",
        "ood_only": "#2f67c7",
    }
    edge_colors = [
        edge_palette.get(str(graph.edges[edge].get("edge_status") or "ood_only"), "#59636e")
        for edge in graph.edges
    ]

    fig, ax = plt.subplots(figsize=(24, 16))
    nx.draw_networkx_edges(
        graph,
        positions,
        width=edge_widths,
        edge_color=edge_colors,
        alpha=0.64,
        arrows=True,
        arrowsize=18,
        node_size=2850,
        connectionstyle="arc3,rad=0.08",
        ax=ax,
    )
    nx.draw_networkx_nodes(
        graph,
        positions,
        node_color=node_colors,
        node_size=2850,
        alpha=node_alpha,
        linewidths=1.1,
        edgecolors="white",
        ax=ax,
    )
    nx.draw_networkx_labels(
        graph,
        positions,
        labels={node: _short_tool_label(node) for node in graph.nodes},
        font_size=8.5,
        font_color="white",
        font_weight="bold",
        ax=ax,
    )

    edge_labels = {}
    for source_tool, target_tool, edge in graph.edges(data=True):
        labels = sorted(edge.get("handoff_counts", {}).keys())
        parameter_text = ", ".join(labels[:3])
        if len(labels) > 3:
            parameter_text += ", ..."
        split_counts = edge.get("split_counts") or {}
        train_count = int(split_counts.get("train") or 0)
        ood_count = int(split_counts.get("ood") or 0)
        edge_labels[(source_tool, target_tool)] = f"{parameter_text}\n(train={train_count}, ood={ood_count})"
    nx.draw_networkx_edge_labels(
        graph,
        positions,
        edge_labels=edge_labels,
        font_size=6.5,
        font_color="#30363c",
        rotate=False,
        label_pos=0.58,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
        ax=ax,
    )

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=backend_colors["sql"], markeredgecolor="white", markersize=12, label="SQL tool"),
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=backend_colors["chroma"], markeredgecolor="white", markersize=12, label="Chroma tool"),
        Line2D([0], [0], color=edge_palette["train"], linewidth=3, label="Handoff present in training"),
        Line2D([0], [0], color=edge_palette["ood_only"], linewidth=3, label="OOD-only handoff"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=False)
    ax.margins(0.12)
    ax.set_title("Tool dependency graph from training and OOD200 task chains", fontsize=19, pad=18)
    ax.text(
        0.5,
        0.985,
        "Directed edges connect adjacent tools; labels show values passed between steps and whether the handoff appears in training or only in OOD200.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=11,
        color="#555555",
    )
    ax.axis("off")
    _save_figure(fig, output_dir, "benchmark_tool_interaction_graph")
    (output_dir / "benchmark_tool_interaction_graph.json").write_text(
        json.dumps(graph_data, indent=2),
        encoding="utf-8",
    )


def _plot_template_universe(
    in_domain_rows: list[dict[str, Any]],
    ood_rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    combined_rows = list(in_domain_rows) + list(ood_rows)
    bucket_counts = Counter(_template_bucket(str(row.get("template_id") or "")) for row in combined_rows)

    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in in_domain_rows:
        grouped_rows[str(row.get("source_file") or "in_domain_fixed_split")].append(row)
    grouped_rows[OOD_TASK_FILE.name].extend(ood_rows)

    file_rows = []
    for source_name, rows in sorted(grouped_rows.items()):
        file_rows.append(
            (
                Path(source_name).stem.replace("_questions", "").replace("chain_instances_", ""),
                len({str(row.get("template_id") or "").strip() for row in rows if str(row.get("template_id") or "").strip()}),
            )
        )

    bucket_order = [
        "Single-answer",
        "Multi-hop",
        "Chroma / Hybrid",
        "OOD auto-derived",
        "OOD curated extensions",
        "OOD electronics",
        "OOD non-electronics",
        "True OOD multi-hop",
    ]
    bucket_colors = {
        "Single-answer": "#4f81bd",
        "Multi-hop": "#62b5a6",
        "Chroma / Hybrid": "#f3a43b",
        "OOD auto-derived": "#8b5fbf",
        "OOD curated extensions": "#b95d48",
        "OOD electronics": "#c46339",
        "OOD non-electronics": "#6f8f3b",
        "True OOD multi-hop": "#d2645d",
    }

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    ax_left, ax_right = axes

    values = [bucket_counts.get(name, 0) for name in bucket_order]
    x = np.arange(len(bucket_order))
    bars = ax_left.bar(x, values, color=[bucket_colors[name] for name in bucket_order], width=0.65)
    _add_value_labels(ax_left, list(bars))
    ax_left.set_ylabel("Unique template count")
    ax_left.set_title("Benchmark template universe")
    ax_left.set_xticks(x, bucket_order, rotation=18, ha="right")
    ax_left.grid(axis="y", alpha=0.25)

    labels = [row[0].replace("_", " ") for row in file_rows]
    values = [row[1] for row in file_rows]
    y = np.arange(len(labels))
    ax_right.barh(y, values, color="#516b91", height=0.68)
    ax_right.set_yticks(y, labels)
    ax_right.invert_yaxis()
    ax_right.set_xlabel("Unique templates contributed")
    ax_right.set_title("Template contribution by source file")
    ax_right.grid(axis="x", alpha=0.25)
    for y_pos, value in zip(y, values):
        ax_right.text(value + 0.25, y_pos, str(value), va="center", ha="left", fontsize=10)

    fig.suptitle("Template composition across the benchmark", fontsize=18, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_figure(fig, output_dir, "benchmark_template_universe")


def _plot_template_distribution(
    split_summaries: dict[str, dict[str, Any]],
    ood_rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    in_domain_templates = sorted(
        set(split_summaries["train"]["template_counts"]).union(split_summaries["test"]["template_counts"]),
        key=_sort_template_ids,
    )
    heatmap = np.array(
        [
            [
                split_summaries["train"]["template_counts"].get(template_id, 0),
                split_summaries["test"]["template_counts"].get(template_id, 0),
            ]
            for template_id in in_domain_templates
        ],
        dtype=float,
    )

    ood_cohort_counts = Counter(_ood_template_cohort(str(row.get("template_id") or "")) for row in ood_rows)
    ordered_cohorts = [
        cohort
        for cohort in ["ext_auto", "ext_cr", "ext_mh", "ood2", "ood_ne_hk", "ood_ne_op", "tmh3", "tmh4", "tmh5"]
        if cohort in ood_cohort_counts
    ]
    ordered_cohorts.extend(
        sorted(cohort for cohort in ood_cohort_counts if cohort not in set(ordered_cohorts))
    )
    cohort_labels = {
        "ext_auto": "Auto-derived extensions",
        "ext_cr": "Curated Chroma extension",
        "ext_mh": "Curated multi-hop extensions",
        "ood2": "OOD electronics replacements",
        "ood_ne_hk": "OOD home_kitchen replacements",
        "ood_ne_op": "OOD office_products replacements",
        "tmh3": "Legacy tmh3 family",
        "tmh4": "Legacy tmh4 family",
        "tmh5": "Legacy tmh5 family",
    }
    cohort_colors = {
        "ext_auto": "#8b5fbf",
        "ext_cr": "#d67c49",
        "ext_mh": "#b95d48",
        "ood2": "#c46339",
        "ood_ne_hk": "#6c5b7b",
        "ood_ne_op": "#6f8f3b",
        "tmh3": "#8b5fbf",
        "tmh4": "#cc7a00",
        "tmh5": "#c46339",
    }

    fig = plt.figure(figsize=(16, 13), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.25)
    ax_heat = fig.add_subplot(gs[0, 0])
    ax_ood = fig.add_subplot(gs[0, 1])

    im = ax_heat.imshow(heatmap, cmap="YlGnBu", aspect="auto")
    ax_heat.set_xticks([0, 1], ["Train", "Test"])
    ax_heat.set_yticks(np.arange(len(in_domain_templates)), [template_id for template_id in in_domain_templates])
    ax_heat.set_title("In-domain template distribution")
    ax_heat.set_xlabel("Split")
    ax_heat.set_ylabel("Template ID")
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.03, pad=0.02)
    cbar.set_label("Task count")

    for row_index in range(heatmap.shape[0]):
        for col_index in range(heatmap.shape[1]):
            value = int(heatmap[row_index, col_index])
            if value > 0:
                ax_heat.text(
                    col_index,
                    row_index,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#081c15" if value < heatmap.max() * 0.6 else "white",
                )

    y = np.arange(len(ordered_cohorts))
    values = [ood_cohort_counts[cohort] for cohort in ordered_cohorts]
    colors = [cohort_colors.get(cohort, "#8b5fbf") for cohort in ordered_cohorts]
    ax_ood.barh(y, values, color=colors, height=0.7)
    ax_ood.set_yticks(y, [cohort_labels.get(cohort, cohort.replace("_", " ")) for cohort in ordered_cohorts])
    ax_ood.invert_yaxis()
    ax_ood.set_xlabel("Task count")
    ax_ood.set_title("OOD200 template-cohort distribution")
    ax_ood.grid(axis="x", alpha=0.25)
    for y_pos, value in zip(y, values):
        ax_ood.text(value + 0.06, y_pos, str(value), va="center", ha="left", fontsize=10)

    fig.suptitle("How tasks are distributed among templates", fontsize=18, y=0.995)
    _save_figure(fig, output_dir, "benchmark_template_distribution")


def _write_summary_json(
    split_summaries: dict[str, dict[str, Any]],
    tool_rows: list[dict[str, Any]],
    task_rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    tool_count_distribution = Counter(int(row["tool_count"]) for row in task_rows if int(row.get("tool_count") or 0) > 0)
    family_distribution = Counter(str(row["family_label"]) for row in task_rows if str(row.get("family_label") or "").strip())
    summary = {
        "tool_count": len([row for row in tool_rows if str(row.get("tool_name") or "").strip()]),
        "tools": [str(row.get("tool_name") or "").strip() for row in tool_rows if str(row.get("tool_name") or "").strip()],
        "task_tool_count_distribution": dict(sorted(tool_count_distribution.items())),
        "task_family_distribution": dict(sorted(family_distribution.items())),
        "train": split_summaries["train"],
        "test": split_summaries["test"],
        "test_ood": split_summaries["test_ood"],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate final-v3 benchmark and Appendix-A figures.")
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--tasks-root", type=Path, default=DEFAULT_TASKS_ROOT)
    parser.add_argument("--ood-file", type=Path, default=DEFAULT_OOD_PATH)
    parser.add_argument("--tool-specs", type=Path, default=DEFAULT_TOOL_SPECS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    _configure_style()

    split_manifest = args.split_manifest.resolve()
    tasks_root = args.tasks_root.resolve()
    output_dir = args.output_dir.resolve()
    tool_rows = _load_tool_specs(args.tool_specs.resolve())
    train_rows = load_fixed_split_task_rows(
        manifest_path=split_manifest,
        tasks_root=tasks_root,
        split="train",
    )
    test_rows = load_fixed_split_task_rows(
        manifest_path=split_manifest,
        tasks_root=tasks_root,
        split="test",
    )
    for row in [*train_rows, *test_rows]:
        if not str(row.get("category_code") or "").strip():
            row["category_code"] = "unlabeled"
    ood_rows = [
        {**row, "split_label": "OOD200"}
        for row in _load_jsonl(args.ood_file.resolve())
    ]

    split_summaries = {
        "train": _split_summary(train_rows),
        "test": _split_summary(test_rows),
        "test_ood": _split_summary(ood_rows),
    }

    # All dataset-level figures must use the same fixed 334/130 in-domain
    # split as the retrieval experiments, rather than the 485-row candidate
    # pool from which the successful agent runs were selected.
    in_domain_rows = [*train_rows, *test_rows]
    all_task_rows = _task_rows_with_metadata(in_domain_rows, ood_rows)

    _plot_split_overview(split_summaries, output_dir)
    _plot_tool_inventory(tool_rows, output_dir)
    _plot_tool_usage_distribution(tool_rows, train_rows, test_rows, ood_rows, output_dir)
    _plot_tool_interaction_graph(tool_rows, [*train_rows, *ood_rows], output_dir)
    _plot_template_universe(in_domain_rows, ood_rows, output_dir)
    _plot_template_distribution(split_summaries, ood_rows, output_dir)
    _plot_tool_count_distribution(all_task_rows, output_dir)
    _write_summary_json(split_summaries, tool_rows, all_task_rows, output_dir)

    print(f"Wrote figures to: {output_dir}")


if __name__ == "__main__":
    main()
