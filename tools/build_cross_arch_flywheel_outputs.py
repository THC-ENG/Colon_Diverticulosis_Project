import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODELS = [
    ("U-Net", "unet", "results/external_benchmark/unet/report.json"),
    ("U-Net++", "unetpp", "results/external_benchmark/unetpp/report.json"),
    ("PraNet", "pranet", "results/external_benchmark/pranet/report.json"),
    ("TransUNet", "transunet", "results/external_benchmark/transunet/report.json"),
    ("SANet", "sanet", "results/external_benchmark/sanet/report.json"),
]

DATASETS = ["CVC-300", "CVC-ColonDB", "ETIS", "PolypGen"]
METRICS = [
    ("Dice", "dice_mean"),
    ("IoU", "iou_mean"),
    ("Precision", "precision_mean"),
    ("Recall", "recall_mean"),
    ("MAE", "mae_mean"),
    ("Boundary-F1", "boundary_f1_mean"),
    ("HD95", "hd95_mean"),
]


def _load_report(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _group(report: dict, dataset: str) -> dict:
    grouped = report["grouped_metrics"]
    if dataset in grouped:
        return grouped[dataset]
    for key, value in grouped.items():
        if key == dataset or key.startswith(dataset + "|"):
            return value
    raise KeyError(dataset)


def _write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.6f}" if isinstance(value, float) else value
                for key, value in row.items()
            })


def _write_md(path: Path, rows: list[dict], fields: list[str]):
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join(["---"] * len(fields)) + " |",
    ]
    for row in rows:
        values = []
        for field in fields:
            value = row[field]
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _overall_rows(repo_root: Path) -> list[dict]:
    rows = []
    for model_name, slug, final_path in MODELS:
        reports = [
            ("L_small only", _load_report(repo_root / f"results/cross_arch_flywheel/lsmall_only/{slug}/report.json")),
            ("L_small + R1 + R2", _load_report(repo_root / final_path)),
        ]
        for setting, report in reports:
            row = {
                "Model": model_name,
                "Training data": setting,
                "N": report.get("num_evaluated_samples", report.get("num_samples", "")),
            }
            for label, key in METRICS:
                row[label] = float(report[key])
            rows.append(row)
    return rows


def _by_dataset_rows(repo_root: Path) -> list[dict]:
    rows = []
    for model_name, slug, final_path in MODELS:
        reports = [
            ("L_small only", _load_report(repo_root / f"results/cross_arch_flywheel/lsmall_only/{slug}/report.json")),
            ("L_small + R1 + R2", _load_report(repo_root / final_path)),
        ]
        for setting, report in reports:
            for dataset in DATASETS:
                group = _group(report, dataset)
                row = {
                    "Model": model_name,
                    "Dataset": dataset,
                    "Training data": setting,
                    "N": group.get("n", ""),
                }
                for label, key in METRICS:
                    row[label] = float(group[key])
                rows.append(row)
    return rows


def _delta_rows(overall_rows: list[dict]) -> list[dict]:
    rows = []
    for model_name, _slug, _final_path in MODELS:
        base = next(r for r in overall_rows if r["Model"] == model_name and r["Training data"] == "L_small only")
        final = next(r for r in overall_rows if r["Model"] == model_name and r["Training data"] == "L_small + R1 + R2")
        row = {"Model": model_name, "Reference": "L_small only", "Compared": "L_small + R1 + R2"}
        for label, _key in METRICS:
            row[f"Delta {label}"] = final[label] - base[label]
        rows.append(row)
    return rows


def _plot_overall_dice_iou(rows: list[dict], out_path: Path):
    model_names = [name for name, _slug, _final_path in MODELS]
    settings = ["L_small only", "L_small + R1 + R2"]
    colors = ["#8FB8DE", "#EE8F76"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180, sharey=True)
    x = np.arange(len(model_names))
    width = 0.34

    for ax, metric in zip(axes, ["Dice", "IoU"]):
        for idx, setting in enumerate(settings):
            values = [
                next(r[metric] for r in rows if r["Model"] == model and r["Training data"] == setting)
                for model in model_names
            ]
            ax.bar(x + (idx - 0.5) * width, values, width=width, label=setting, color=colors[idx])
        ax.set_title(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=18, ha="right")
        ax.set_ylim(0, 0.8)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("External mean score")
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncols=2)
    fig.suptitle("Cross-architecture Effect of Flywheel Pseudo-label Expansion", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_delta(rows: list[dict], out_path: Path):
    model_names = [row["Model"] for row in rows]
    metrics = ["Delta Dice", "Delta IoU", "Delta Precision", "Delta Boundary-F1"]
    colors = ["#77AADD", "#99DD88", "#EE8866", "#AA99DD"]
    x = np.arange(len(model_names))
    width = 0.18

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=180)
    for idx, metric in enumerate(metrics):
        values = [row[metric] for row in rows]
        ax.bar(x + (idx - 1.5) * width, values, width=width, label=metric.replace("Delta ", ""), color=colors[idx])

    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_title("Metric Delta: L_small + R1 + R2 minus L_small only")
    ax.set_ylabel("Delta")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _write_summary(out_dir: Path, overall_rows: list[dict], delta_rows: list[dict]):
    lines = [
        "# Cross-architecture Flywheel Experiment",
        "",
        "This experiment compares each architecture trained with `L_small only` against the same architecture trained with `L_small + R1 + R2`.",
        "",
        "## Overall Dice/IoU",
        "",
        "| Model | L_small Dice | Flywheel Dice | Delta Dice | L_small IoU | Flywheel IoU | Delta IoU |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model_name, _slug, _final_path in MODELS:
        base = next(r for r in overall_rows if r["Model"] == model_name and r["Training data"] == "L_small only")
        final = next(r for r in overall_rows if r["Model"] == model_name and r["Training data"] == "L_small + R1 + R2")
        delta = next(r for r in delta_rows if r["Model"] == model_name)
        lines.append(
            f"| {model_name} | {base['Dice']:.4f} | {final['Dice']:.4f} | {delta['Delta Dice']:+.4f} | "
            f"{base['IoU']:.4f} | {final['IoU']:.4f} | {delta['Delta IoU']:+.4f} |"
        )
    lines.append("")
    out_dir.joinpath("cross_arch_flywheel_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "results/cross_arch_flywheel"
    out_dir.mkdir(parents=True, exist_ok=True)

    overall_rows = _overall_rows(repo_root)
    by_dataset_rows = _by_dataset_rows(repo_root)
    deltas = _delta_rows(overall_rows)

    overall_fields = ["Model", "Training data", "N"] + [label for label, _key in METRICS]
    by_dataset_fields = ["Model", "Dataset", "Training data", "N"] + [label for label, _key in METRICS]
    delta_fields = ["Model", "Reference", "Compared"] + [f"Delta {label}" for label, _key in METRICS]

    _write_csv(out_dir / "cross_arch_flywheel_overall.csv", overall_rows, overall_fields)
    _write_md(out_dir / "cross_arch_flywheel_overall.md", overall_rows, overall_fields)
    _write_csv(out_dir / "cross_arch_flywheel_by_dataset.csv", by_dataset_rows, by_dataset_fields)
    _write_md(out_dir / "cross_arch_flywheel_by_dataset.md", by_dataset_rows, by_dataset_fields)
    _write_csv(out_dir / "cross_arch_flywheel_delta.csv", deltas, delta_fields)
    _write_md(out_dir / "cross_arch_flywheel_delta.md", deltas, delta_fields)
    _plot_overall_dice_iou(overall_rows, out_dir / "cross_arch_flywheel_overall_dice_iou.png")
    _plot_delta(deltas, out_dir / "cross_arch_flywheel_delta_metrics.png")
    _write_summary(out_dir, overall_rows, deltas)

    print(f"[saved] {out_dir / 'cross_arch_flywheel_overall.md'}")
    print(f"[saved] {out_dir / 'cross_arch_flywheel_by_dataset.md'}")
    print(f"[saved] {out_dir / 'cross_arch_flywheel_delta.md'}")
    print(f"[saved] {out_dir / 'cross_arch_flywheel_overall_dice_iou.png'}")
    print(f"[saved] {out_dir / 'cross_arch_flywheel_delta_metrics.png'}")
    print(f"[saved] {out_dir / 'cross_arch_flywheel_summary.md'}")


if __name__ == "__main__":
    main()
