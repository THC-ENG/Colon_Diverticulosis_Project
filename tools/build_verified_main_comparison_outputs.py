import csv
import json
from pathlib import Path

import cv2
import numpy as np


MODEL_SPECS = [
    ("U-Net", "results/external_benchmark/unet/report.json", "results/external_benchmark/unet/per_sample.csv", "results/external_benchmark/unet/preds"),
    ("U-Net++", "results/external_benchmark/unetpp/report.json", "results/external_benchmark/unetpp/per_sample.csv", "results/external_benchmark/unetpp/preds"),
    ("PraNet", "results/external_benchmark/pranet/report.json", "results/external_benchmark/pranet/per_sample.csv", "results/external_benchmark/pranet/preds"),
    ("TransUNet", "results/external_benchmark/transunet/report.json", "results/external_benchmark/transunet/per_sample.csv", "results/external_benchmark/transunet/preds"),
    ("SAM-ViT-B", "results/external_benchmark/sam_vit_b_box/report.json", "results/external_benchmark/sam_vit_b_box/per_sample.csv", "results/external_benchmark/sam_vit_b_box/preds"),
    ("MobileSAM", "results/external_benchmark/mobile_sam_box/report.json", "results/external_benchmark/mobile_sam_box/per_sample.csv", "results/external_benchmark/mobile_sam_box/preds"),
    ("Ours", "results/external_benchmark/ours_full_pipeline/report.json", "results/external_benchmark/ours_full_pipeline/per_sample.csv", "results/external_benchmark/ours_full_pipeline/preds"),
]

SAMPLES = [
    ("CVC-300", "cvc300_0008"),
    ("ETIS", "etis_0035"),
    ("PolypGen", "pgh_c5_0121"),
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


def _resolve(path_text: str, repo_root: Path) -> Path:
    p = Path(path_text)
    return p if p.is_absolute() else repo_root / p


def _read_manifest(repo_root: Path) -> dict[str, dict]:
    out = {}
    for row in _read_csv(repo_root / "data/joint_polyp_v1/manifest/samples_v1.csv"):
        if row.get("subset") != "external":
            continue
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


def _put_centered_text(canvas: np.ndarray, text: str, center_x: int, baseline_y: int, font_scale: float):
    (tw, _th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.putText(canvas, text, (int(center_x - tw / 2), baseline_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), 1, cv2.LINE_AA)


def _put_centered_text_xy(canvas: np.ndarray, text: str, center_x: int, center_y: int, font_scale: float):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.putText(canvas, text, (int(center_x - tw / 2), int(center_y + th / 2)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (35, 35, 35), 1, cv2.LINE_AA)


def _make_figure(repo_root: Path, out_path: Path):
    manifest = _read_manifest(repo_root)
    panel_size = 176
    gap = 8
    left_label_w = 88
    header_h = 30
    cols = ["Image", "GT"] + [name for name, _report, _csv, _pred in MODEL_SPECS]
    width = left_label_w + len(cols) * panel_size + (len(cols) - 1) * gap
    height = header_h + len(SAMPLES) * panel_size + (len(SAMPLES) - 1) * gap
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    for idx, col in enumerate(cols):
        x = left_label_w + idx * (panel_size + gap)
        _put_centered_text(canvas, col, x + panel_size // 2, 22, 0.48)

    selected_rows = []
    for row_idx, (source, sample_id) in enumerate(SAMPLES):
        row = manifest[sample_id]
        image_bgr = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(row["image_path"])
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]
        gt_mask = _load_mask(Path(row["mask_path"]), (w, h))
        y = header_h + row_idx * (panel_size + gap)
        _put_centered_text_xy(canvas, source, left_label_w // 2, y + panel_size // 2, 0.42)
        panels = [_fit_square(image_rgb, panel_size), _gt_panel(image_rgb, gt_mask, panel_size)]
        selected = {"source": source, "id": sample_id}
        for model_name, _report, per_sample_csv, pred_root in MODEL_SPECS:
            pred = _load_mask(repo_root / pred_root / source / f"{sample_id}.png", (w, h))
            panels.append(_prediction_panel(image_rgb, pred, gt_mask, panel_size))
            metrics = {r["id"]: r for r in _read_csv(repo_root / per_sample_csv)}
            selected[f"{model_name}_dice"] = f"{float(metrics[sample_id]['dice']):.4f}"
        selected_rows.append(selected)
        for col_idx, panel in enumerate(panels):
            x = left_label_w + col_idx * (panel_size + gap)
            canvas[y:y + panel_size, x:x + panel_size] = panel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    with out_path.with_name("selected_samples.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["source", "id"] + [f"{name}_dice" for name, _r, _c, _p in MODEL_SPECS]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected_rows)


def main():
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "results/main_comparison_verified"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for model_name, report_path, _per_sample, _pred_root in MODEL_SPECS:
        report = _load_report(repo_root / report_path)
        n = report.get("num_evaluated_samples", report.get("num_samples", ""))
        if not n and "grouped_metrics" in report:
            n = sum(int(group.get("n", 0)) for group in report["grouped_metrics"].values())
        row = {"Model": model_name, "N": n}
        for label, key in METRICS:
            row[label] = float(report[key])
        rows.append(row)
    fields = ["Model", "N"] + [label for label, _key in METRICS]
    _write_csv(out_dir / "main_comparison_verified_overall.csv", rows, fields)
    _write_md(out_dir / "main_comparison_verified_overall.md", rows, fields)
    _make_figure(repo_root, out_dir / "main_comparison_verified_three_examples.png")
    print(f"[saved] {out_dir / 'main_comparison_verified_overall.md'}")
    print(f"[saved] {out_dir / 'main_comparison_verified_three_examples.png'}")


if __name__ == "__main__":
    main()
