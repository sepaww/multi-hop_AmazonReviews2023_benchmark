from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from benchmark.rag.embeddings import DEFAULT_OLLAMA_MODEL, create_embedder
from benchmark.tasks.question_generation import read_jsonl


@dataclass
class QuestionPoint:
    question: str
    category: str
    source_file: str
    instance_id: str | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def select_question_text(row: Mapping[str, Any], question_fields: Sequence[str]) -> str:
    for field in question_fields:
        text = _clean_text(row.get(field))
        if text:
            return text
    return ""


def _logic_chain_label(row: Mapping[str, Any]) -> str:
    chain = row.get("logic_chain")
    if not isinstance(chain, list):
        return "unknown_logic_chain"
    actions: list[str] = []
    for step in chain:
        if not isinstance(step, Mapping):
            continue
        action = _clean_text(step.get("action"))
        if action:
            actions.append(action)
    if actions:
        return " -> ".join(actions)
    return "unknown_logic_chain"


def category_from_chain_logic(row: Mapping[str, Any], *, mode: str = "template_id") -> str:
    selected_mode = str(mode).strip().lower()
    if selected_mode == "logic_chain":
        return _logic_chain_label(row)

    template_id = _clean_text(row.get("template_id"))
    if template_id:
        return template_id
    return _logic_chain_label(row)


def _resolve_input_paths(
    *,
    base_dir: Path,
    source_files: Sequence[str] | None,
    source_glob: str,
) -> list[Path]:
    if source_files:
        resolved: list[Path] = []
        for raw in source_files:
            path = Path(str(raw))
            candidate = path if path.is_absolute() else (base_dir / path)
            resolved.append(candidate.resolve())
        missing = [path for path in resolved if not path.exists() or not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Input files not found: {', '.join(str(path) for path in missing)}")
        return sorted(resolved)

    matches = sorted(path.resolve() for path in base_dir.glob(str(source_glob)) if path.is_file())
    if not matches:
        raise FileNotFoundError(f"No files matched glob '{source_glob}' under {base_dir}.")
    return matches


def _load_question_points(
    *,
    input_paths: Sequence[Path],
    question_fields: Sequence[str],
    category_mode: str,
    max_points: int | None,
) -> tuple[list[QuestionPoint], dict[str, int]]:
    points: list[QuestionPoint] = []
    stats = {"rows_seen": 0, "rows_with_question": 0, "rows_skipped_missing_question": 0}
    limit = None if max_points is None else max(0, int(max_points))

    for input_path in input_paths:
        rows = read_jsonl(input_path)
        for row in rows:
            stats["rows_seen"] += 1
            if limit is not None and len(points) >= limit:
                return points, stats
            if not isinstance(row, Mapping):
                stats["rows_skipped_missing_question"] += 1
                continue
            question = select_question_text(row, question_fields)
            if not question:
                stats["rows_skipped_missing_question"] += 1
                continue
            category = category_from_chain_logic(row, mode=category_mode)
            instance_id_raw = _clean_text(row.get("instance_id"))
            points.append(
                QuestionPoint(
                    question=question,
                    category=category,
                    source_file=str(input_path),
                    instance_id=(instance_id_raw or None),
                )
            )
            stats["rows_with_question"] += 1
    return points, stats


def _build_ollama_embedder(
    *,
    config: Mapping[str, Any],
    embedding_model: str,
    base_url: str | None,
    timeout_seconds: int | None,
    max_batch_size: int | None,
):
    chroma_cfg_raw = config.get("chroma", {})
    chroma_cfg = dict(chroma_cfg_raw) if isinstance(chroma_cfg_raw, Mapping) else {}
    ollama_cfg_raw = chroma_cfg.get("ollama", {})
    ollama_cfg = dict(ollama_cfg_raw) if isinstance(ollama_cfg_raw, Mapping) else {}

    ollama_cfg["model"] = str(embedding_model).strip() or DEFAULT_OLLAMA_MODEL
    if base_url is not None:
        ollama_cfg["base_url"] = str(base_url).strip()
    if timeout_seconds is not None:
        ollama_cfg["timeout_seconds"] = int(timeout_seconds)
    if max_batch_size is not None:
        ollama_cfg["max_batch_size"] = int(max_batch_size)
    # Force chunk pooling so long questions are split and mean-pooled automatically.
    ollama_cfg["chunk_pooling"] = True

    chroma_cfg["embedding"] = "ollama"
    chroma_cfg["ollama"] = ollama_cfg
    return create_embedder(chroma_cfg)


def _require_projection_deps():
    try:
        import numpy as np
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing visualization dependencies. Install with: pip install numpy matplotlib scikit-learn"
        ) from exc
    return np, PCA, TSNE


def _require_plotting_deps():
    try:
        from matplotlib import colors as mcolors
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing plotting dependency. Install with: pip install matplotlib"
        ) from exc
    return plt, mcolors


def _build_palette(categories: Sequence[str]) -> dict[str, str]:
    plt, mcolors = _require_plotting_deps()
    ordered = sorted({str(value) for value in categories if str(value).strip()})
    if not ordered:
        return {}
    cmap = plt.get_cmap("tab20", len(ordered))
    palette: dict[str, str] = {}
    for index, category in enumerate(ordered):
        palette[category] = mcolors.to_hex(cmap(index))
    return palette


def _plot_projection(
    *,
    points: Sequence[QuestionPoint],
    coordinates: Any,
    palette: Mapping[str, str],
    output_path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    np, _PCA, _TSNE = _require_projection_deps()
    plt, _mcolors = _require_plotting_deps()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(12, 8))
    coords = np.asarray(coordinates)
    categories = sorted({point.category for point in points})
    for category in categories:
        indices = [idx for idx, point in enumerate(points) if point.category == category]
        if not indices:
            continue
        axis.scatter(
            coords[indices, 0],
            coords[indices, 1],
            s=20,
            alpha=0.82,
            label=category,
            color=palette.get(category, "#4c78a8"),
        )

    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.2)
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def generate_question_embedding_visualizations(
    *,
    config: Mapping[str, Any],
    base_dir: Path,
    source_files: Sequence[str] | None,
    source_glob: str,
    question_fields: Sequence[str],
    category_mode: str,
    embedding_model: str,
    base_url: str | None,
    timeout_seconds: int | None,
    max_batch_size: int | None,
    max_points: int | None,
    tsne_perplexity: float,
    seed: int,
    tsne_output_path: Path,
    pca_output_path: Path,
) -> dict[str, Any]:
    question_fields_clean = [field.strip() for field in question_fields if field and field.strip()]
    if not question_fields_clean:
        raise ValueError("question_fields must contain at least one field name.")

    input_paths = _resolve_input_paths(
        base_dir=base_dir,
        source_files=source_files,
        source_glob=source_glob,
    )
    points, load_stats = _load_question_points(
        input_paths=input_paths,
        question_fields=question_fields_clean,
        category_mode=category_mode,
        max_points=max_points,
    )
    if len(points) < 2:
        raise ValueError(f"Need at least 2 questions to visualize, found {len(points)}.")

    embedder = _build_ollama_embedder(
        config=config,
        embedding_model=embedding_model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        max_batch_size=max_batch_size,
    )
    vectors = embedder.embed_documents([point.question for point in points])
    if not vectors:
        raise RuntimeError("Embedding generation returned zero vectors.")
    dim = len(vectors[0])
    if dim <= 1:
        raise RuntimeError(f"Embedding vectors must have at least 2 dimensions, received {dim}.")

    np, PCA, TSNE = _require_projection_deps()
    matrix = np.asarray(vectors, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != len(points):
        raise RuntimeError("Embedding matrix had an unexpected shape.")

    max_allowed_perplexity = max(1.0, float(len(points) - 1))
    applied_perplexity = min(float(tsne_perplexity), max_allowed_perplexity)
    if applied_perplexity <= 0:
        applied_perplexity = 1.0

    tsne = TSNE(
        n_components=2,
        perplexity=applied_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=int(seed),
    )
    tsne_coordinates = tsne.fit_transform(matrix)

    pca = PCA(n_components=2)
    pca_coordinates = pca.fit_transform(matrix)

    categories = [point.category for point in points]
    palette = _build_palette(categories)
    _plot_projection(
        points=points,
        coordinates=tsne_coordinates,
        palette=palette,
        output_path=tsne_output_path,
        title="Question Embeddings: t-SNE",
        xlabel="t-SNE 1",
        ylabel="t-SNE 2",
    )
    _plot_projection(
        points=points,
        coordinates=pca_coordinates,
        palette=palette,
        output_path=pca_output_path,
        title="Question Embeddings: PCA (2D)",
        xlabel="PCA 1",
        ylabel="PCA 2",
    )

    category_counts: dict[str, int] = {}
    for category in categories:
        category_counts[category] = category_counts.get(category, 0) + 1

    summary = {
        "generated_at": _utc_now_iso(),
        "source_files": [str(path) for path in input_paths],
        "question_fields": question_fields_clean,
        "category_mode": category_mode,
        "points_total": len(points),
        "embedding_dimension": int(matrix.shape[1]),
        "category_counts": dict(sorted(category_counts.items(), key=lambda item: item[0])),
        "color_palette": dict(sorted(palette.items(), key=lambda item: item[0])),
        "load_stats": load_stats,
        "embedding": {
            "provider": "ollama",
            "model": str(getattr(embedder, "model", str(embedding_model).strip() or DEFAULT_OLLAMA_MODEL)),
            "base_url": (
                str(getattr(embedder, "base_url"))
                if getattr(embedder, "base_url", None) is not None
                else (str(base_url).strip() if base_url is not None else None)
            ),
            "chunk_pooling_mean_enabled": bool(getattr(embedder, "chunk_pooling", True)),
        },
        "tsne": {
            "output_path": str(tsne_output_path),
            "perplexity_requested": float(tsne_perplexity),
            "perplexity_used": float(applied_perplexity),
        },
        "pca": {
            "output_path": str(pca_output_path),
            "explained_variance_ratio": [float(value) for value in pca.explained_variance_ratio_.tolist()],
        },
    }
    return summary


def write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
