import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


MODELS = [
    (
        "U-Net",
        "results/cross_arch_flywheel/lsmall_only/unet/report.json",
        "results/cross_arch_flywheel/lsmall_only/unet/per_sample.csv",
        "results/cross_arch_flywheel/lsmall_only/unet/preds",
        "results/external_benchmark/unet/report.json",
        "results/external_benchmark/unet/per_sample.csv",
        "results/external_benchmark/unet/preds",
    ),
    (
        "DeepLabV3+",
        "results/expanded_baselines/deeplabv3plus_lsmall_only/report.json",
        "results/expanded_baselines/deeplabv3plus_lsmall_only/per_sample.csv",
        "results/expanded_baselines/deeplabv3plus_lsmall_only/preds",
        "results/expanded_baselines/deeplabv3plus_final/report.json",
        "results/expanded_baselines/deeplabv3plus_final/per_sample.csv",
        "results/expanded_baselines/deeplabv3plus_final/preds",
    ),
    (
        "TransUNet",
        "results/cross_arch_flywheel/lsmall_only/transunet/report.json",
        "results/cross_arch_flywheel/lsmall_only/transunet/per_sample.csv",
        "results/cross_arch_flywheel/lsmall_only/transunet/preds",
        "results/external_benchmark/transunet/report.json",
        "results/external_benchmark/transunet/per_sample.csv",
        "results/external_benchmark/transunet/preds",
    ),
    (
        "SegFormer-B0",
        "results/expanded_baselines/segformerb0_lsmall_only/report.json",
        "results/expanded_baselines/segformerb0_lsmall_only/per_sample.csv",
        "results/expanded_baselines/segformerb0_lsmall_only/preds",
        "results/expanded_baselines/segformerb0_final/report.json",
        "results/expanded_baselines/segformerb0_final/per_sample.csv",
        "results/expanded_baselines/segformerb0_final/preds",
    ),
    (
        "Ours",
        "results/student_data_ablation/lsmall_only/report.json",
        "results/student_data_ablation/lsmall_only/per_sample.csv",
        "results/student_data_ablation/lsmall_only/preds",
        "results/external_benchmark/ours_full_pipeline/report.json",
        "results/external_benchmark/ours_full_pipeline/per_sample.csv",
        "results/external_benchmark/ours_full_pipeline/preds",
    ),
]

METRICS = [
    ("Dice", "dice_mean"),
    ("IoU", "iou_mean"),
    ("Precision", "precision_mean"),
    ("Recall", "recall_mean"),
    ("MAE", "mae_mean"),
    ("Boundary-F1", "boundary_f1_mean"),
    ("HD95", "hd95_mean"),
]

SAMPLE = ("PolypGen", "pgh_c6_0014")


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _load_report(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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


def _tex_training_label(text: str) -> str:
    if text == "L_small only":
        return r"$L_{\mathrm{small}}$ only"
    if text == "L_small + R1 + R2":
        return r"$L_{\mathrm{small}}$ + R1 + R2"
    return text.replace("_", r"\_")


def _write_tex(path: Path, rows: list[dict]):
    metric_names = [label for label, _key in METRICS]
    lower_is_better = {"MAE", "HD95"}
    by_model = {model: [r for r in rows if r["Model"] == model] for model, *_ in MODELS}

    def fmt(model_rows: list[dict], row: dict, metric: str) -> str:
        value = float(row[metric])
        vals = [float(r[metric]) for r in model_rows]
        best = min(vals) if metric in lower_is_better else max(vals)
        text = f"{value:.4f}"
        if abs(value - best) < 5e-5:
            return f"\\textbf{{{text}}}"
        return text

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Effect of flywheel-generated pseudo-label expansion across representative architectures and the proposed student model.}",
        r"\label{tab:representative_flywheel}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Model & Training data & Dice & IoU & Precision & Recall & MAE & Boundary-F1 & HD95 \\",
        r"\midrule",
    ]
    for idx, (model, *_paths) in enumerate(MODELS):
        model_rows = by_model[model]
        lines.append(rf"\multirow{{2}}{{*}}{{{model}}}")
        for row in model_rows:
            metric_cells = " & ".join(fmt(model_rows, row, metric) for metric in metric_names)
            lines.append(rf"& {_tex_training_label(row['Training data'])} & {metric_cells} \\")
        if idx != len(MODELS) - 1:
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_rows(repo_root: Path) -> tuple[list[dict], list[dict]]:
    rows = []
    deltas = []
    for model, l_report, _l_csv, _l_pred, f_report, _f_csv, _f_pred in MODELS:
        reports = [
            ("L_small only", _load_report(repo_root / l_report)),
            ("L_small + R1 + R2", _load_report(repo_root / f_report)),
        ]
        model_rows = []
        for setting, report in reports:
            n = report.get("num_evaluated_samples", report.get("num_samples", ""))
            if not n and "grouped_metrics" in report:
                n = sum(int(group.get("n", 0)) for group in report["grouped_metrics"].values())
            row = {"Model": model, "Training data": setting, "N": n}
            for label, key in METRICS:
                row[label] = float(report[key])
            rows.append(row)
            model_rows.append(row)
        delta = {"Model": model, "Reference": "L_small only", "Compared": "L_small + R1 + R2"}
        for label, _key in METRICS:
            delta[f"Delta {label}"] = model_rows[1][label] - model_rows[0][label]
        deltas.append(delta)
    return rows, deltas


def _plot(rows: list[dict], out_path: Path):
    model_names = [m[0] for m in MODELS]
    settings = ["L_small only", "L_small + R1 + R2"]
    colors = ["#8FB8DE", "#EE8F76"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=180, sharey=True)
    x = np.arange(len(model_names))
    width = 0.34
    for ax, metric in zip(axes, ["Dice", "IoU"]):
        for idx, setting in enumerate(settings):
            values = [
                next(r[metric] for r in rows if r["Model"] == model and r["Training data"] == setting)
                for model in model_names
            ]
            ax.bar(x + (idx - 0.5) * width, values, width=width, color=colors[idx], label=setting)
        ax.set_title(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=18, ha="right")
        ax.set_ylim(0, 0.7)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("External mean score")
    axes[1].legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.45, 1.16))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _resolve(path_text: str, repo_root: Path) -> Path:
    p = Path(path_text)
    return p if p.is_absolute() else repo_root / p


def _read_manifest(repo_root: Path) -> dict[str, dict]:
    rows = _read_csv(repo_root / "data/joint_polyp_v1/manifest/samples_v1.csv")
    out = {}
    for row in rows:
        if row.get("subset") == "external":
            row = dict(row)
            row["image_path"] = str(_resolve(row["image_path"], repo_root))
            row["mask_path"] = str(_resolve(row["mask_path"], repo_root))
            out[row["id"]] = row
    return out


def _load_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape[:2] != (size[1], size[0]):
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8)


def _fit_square(image_rgb: np.ndarray, panel_size: int) -> np.ndarray:
    h0, w0 = image_rgb.shape[:2]
    scale = min(panel_size / max(h0, w0), 1.0)
    w = int(round(w0 * scale))
    h = int(round(h0 * scale))
    resized = cv2.resize(image_rgb, (w, h), interpolation=cv2.INTER_AREA)
    canvas = np.full((panel_size, panel_size, 3), 255, dtype=np.uint8)
    x0 = (panel_size - w) // 2
    y0 = (panel_size - h) // 2
    canvas[y0:y0 + h, x0:x0 + w] = resized
    return canvas


def _prediction_panel(image_rgb: np.ndarray, pred_mask: np.ndarray, gt_mask: np.ndarray, panel_size: int) -> np.ndarray:
    panel = _fit_square(image_rgb, panel_size)
    h0, w0 = image_rgb.shape[:2]
    scale = min(panel_size / max(h0, w0), 1.0)
    w = int(round(w0 * scale))
    h = int(round(h0 * scale))
    pred = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    gt = cv2.resize(gt_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    x0 = (panel_size - w) // 2
    y0 = (panel_size - h) // 2
    cyan = np.array([0, 194, 255], dtype=np.uint8)
    crop = panel[y0:y0 + h, x0:x0 + w]
    crop[pred > 0] = (0.48 * crop[pred > 0] + 0.52 * cyan).astype(np.uint8)
    panel[y0:y0 + h, x0:x0 + w] = crop
    contours, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(panel[y0:y0 + h, x0:x0 + w], contours, -1, (76, 220, 96), 1)
    return panel


def _gt_panel(image_rgb: np.ndarray, gt_mask: np.ndarray, panel_size: int) -> np.ndarray:
    panel = _fit_square(image_rgb, panel_size)
    h0, w0 = image_rgb.shape[:2]
    scale = min(panel_size / max(h0, w0), 1.0)
    w = int(round(w0 * scale))
    h = int(round(h0 * scale))
    gt = cv2.resize(gt_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    x0 = (panel_size - w) // 2
    y0 = (panel_size - h) // 2
    green = np.array([76, 220, 96], dtype=np.uint8)
    crop = panel[y0:y0 + h, x0:x0 + w]
    crop[gt > 0] = (0.42 * crop[gt > 0] + 0.58 * green).astype(np.uint8)
    panel[y0:y0 + h, x0:x0 + w] = crop
    return panel


def _put_centered_text(canvas: np.ndarray, text: str, center_x: int, baseline_y: int, font_scale: float):
    (tw, _th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.putText(canvas, text, (int(center_x - tw / 2), baseline_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), 1, cv2.LINE_AA)


def _put_centered_text_xy(canvas: np.ndarray, text: str, center_x: int, center_y: int, font_scale: float):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.putText(
        canvas,
        text,
        (int(center_x - tw / 2), int(center_y + th / 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (35, 35, 35),
        1,
        cv2.LINE_AA,
    )


def _make_figure(repo_root: Path, out_path: Path):
    source, sample_id = SAMPLE
    manifest = _read_manifest(repo_root)
    row = manifest[sample_id]
    image_bgr = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(row["image_path"])
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    gt_mask = _load_mask(Path(row["mask_path"]), (w, h))

    panel_size = 168
    gap = 8
    header_h = 30
    left_label_w = 86
    cols = ["Image", "GT"] + [model for model, *_paths in MODELS]
    width = left_label_w + len(cols) * panel_size + (len(cols) - 1) * gap
    height = header_h + 2 * panel_size + gap
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    for idx, col in enumerate(cols):
        x = left_label_w + idx * (panel_size + gap)
        _put_centered_text(canvas, col, x + panel_size // 2, 22, 0.40)

    row_specs = [
        ("L_small", [paths[3] for paths in MODELS]),
        ("+R1+R2", [paths[6] for paths in MODELS]),
    ]
    for row_idx, (row_label, pred_roots) in enumerate(row_specs):
        y = header_h + row_idx * (panel_size + gap)
        _put_centered_text_xy(canvas, row_label, left_label_w // 2, y + panel_size // 2, 0.42)
        panels = [_fit_square(image_rgb, panel_size), _gt_panel(image_rgb, gt_mask, panel_size)]
        for pred_root in pred_roots:
            pred = _load_mask(repo_root / pred_root / source / f"{sample_id}.png", (w, h))
            panels.append(_prediction_panel(image_rgb, pred, gt_mask, panel_size))
        for col_idx, panel in enumerate(panels):
            x = left_label_w + col_idx * (panel_size + gap)
            canvas[y:y + panel_size, x:x + panel_size] = panel

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def main():
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "results/representative_flywheel"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, deltas = _build_rows(repo_root)

    overall_fields = ["Model", "Training data", "N"] + [label for label, _key in METRICS]
    delta_fields = ["Model", "Reference", "Compared"] + [f"Delta {label}" for label, _key in METRICS]
    _write_csv(out_dir / "representative_flywheel_overall.csv", rows, overall_fields)
    _write_md(out_dir / "representative_flywheel_overall.md", rows, overall_fields)
    _write_tex(out_dir / "representative_flywheel_overall.tex", rows)
    _write_csv(out_dir / "representative_flywheel_delta.csv", deltas, delta_fields)
    _write_md(out_dir / "representative_flywheel_delta.md", deltas, delta_fields)
    _plot(rows, out_dir / "representative_flywheel_dice_iou.png")
    _make_figure(repo_root, out_dir / "representative_flywheel_same_sample_horizontal.png")

    print(f"[saved] {out_dir / 'representative_flywheel_overall.md'}")
    print(f"[saved] {out_dir / 'representative_flywheel_overall.tex'}")
    print(f"[saved] {out_dir / 'representative_flywheel_delta.md'}")
    print(f"[saved] {out_dir / 'representative_flywheel_dice_iou.png'}")
    print(f"[saved] {out_dir / 'representative_flywheel_same_sample_horizontal.png'}")


if __name__ == "__main__":
    main()
