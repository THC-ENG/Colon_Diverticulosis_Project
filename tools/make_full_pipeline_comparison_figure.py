import csv
from pathlib import Path

import cv2
import numpy as np


SAMPLES = [
    ("CVC-300", "cvc300_0008"),
    ("ETIS", "etis_0035"),
    ("PolypGen", "pgh_c5_0121"),
]

MODEL_SPECS = [
    ("U-Net", "results/external_benchmark/unet/preds", "results/external_benchmark/unet/per_sample.csv"),
    ("U-Net++", "results/external_benchmark/unetpp/preds", "results/external_benchmark/unetpp/per_sample.csv"),
    ("PraNet", "results/external_benchmark/pranet/preds", "results/external_benchmark/pranet/per_sample.csv"),
    ("TransUNet", "results/external_benchmark/transunet/preds", "results/external_benchmark/transunet/per_sample.csv"),
    ("SANet", "results/external_benchmark/sanet/preds", "results/external_benchmark/sanet/per_sample.csv"),
    ("SAM", "results/external_benchmark/sam_vit_b_box/preds", "results/external_benchmark/sam_vit_b_box/per_sample.csv"),
    ("MobileSAM", "results/external_benchmark/mobile_sam_box/preds", "results/external_benchmark/mobile_sam_box/per_sample.csv"),
    ("Ours", "results/external_benchmark/ours_full_pipeline/preds", "results/external_benchmark/ours_full_pipeline/per_sample.csv"),
]


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _resolve(path_text: str, repo_root: Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else repo_root / path


def _read_manifest(repo_root: Path) -> dict[str, dict]:
    manifest = {}
    for row in _read_csv(repo_root / "data/joint_polyp_v1/manifest/samples_v1.csv"):
        if row.get("subset") != "external":
            continue
        row = dict(row)
        row["image_path"] = str(_resolve(row["image_path"], repo_root))
        row["mask_path"] = str(_resolve(row["mask_path"], repo_root))
        manifest[row["id"]] = row
    return manifest


def _read_metrics(repo_root: Path) -> dict[str, dict[str, dict]]:
    metrics = {}
    for model_name, _pred_root, csv_path in MODEL_SPECS:
        metrics[model_name] = {row["id"]: row for row in _read_csv(repo_root / csv_path)}
    return metrics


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


def _draw_contour(panel: np.ndarray, mask: np.ndarray, image_shape: tuple[int, int], color: tuple[int, int, int], thickness: int = 1):
    panel_size = panel.shape[0]
    h0, w0 = image_shape
    scale = min(panel_size / max(h0, w0), 1.0)
    w = int(round(w0 * scale))
    h = int(round(h0 * scale))
    resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    x0 = (panel_size - w) // 2
    y0 = (panel_size - h) // 2
    contours, _ = cv2.findContours(resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(panel[y0:y0 + h, x0:x0 + w], contours, -1, color, thickness)


def _gt_panel(image_rgb: np.ndarray, gt_mask: np.ndarray, panel_size: int) -> np.ndarray:
    panel = _fit_square(image_rgb, panel_size)
    overlay = panel.copy()
    h0, w0 = image_rgb.shape[:2]
    scale = min(panel_size / max(h0, w0), 1.0)
    w = int(round(w0 * scale))
    h = int(round(h0 * scale))
    gt = cv2.resize(gt_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    x0 = (panel_size - w) // 2
    y0 = (panel_size - h) // 2
    green = np.array([76, 220, 96], dtype=np.uint8)
    crop = overlay[y0:y0 + h, x0:x0 + w]
    crop[gt > 0] = (0.42 * crop[gt > 0] + 0.58 * green).astype(np.uint8)
    overlay[y0:y0 + h, x0:x0 + w] = crop
    _draw_contour(overlay, gt_mask, image_rgb.shape[:2], (46, 180, 65), thickness=1)
    return overlay


def _prediction_panel(image_rgb: np.ndarray, pred_mask: np.ndarray, gt_mask: np.ndarray, panel_size: int) -> np.ndarray:
    panel = _fit_square(image_rgb, panel_size)
    h0, w0 = image_rgb.shape[:2]
    scale = min(panel_size / max(h0, w0), 1.0)
    w = int(round(w0 * scale))
    h = int(round(h0 * scale))
    pred = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    x0 = (panel_size - w) // 2
    y0 = (panel_size - h) // 2

    cyan = np.array([0, 194, 255], dtype=np.uint8)
    crop = panel[y0:y0 + h, x0:x0 + w]
    crop[pred > 0] = (0.48 * crop[pred > 0] + 0.52 * cyan).astype(np.uint8)
    panel[y0:y0 + h, x0:x0 + w] = crop
    _draw_contour(panel, gt_mask, image_rgb.shape[:2], (76, 220, 96), thickness=1)
    return panel


def _put_centered_text(canvas: np.ndarray, text: str, center_x: int, baseline_y: int, font_scale: float, color: tuple[int, int, int], thickness: int = 1):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.putText(canvas, text, (int(center_x - tw / 2), baseline_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)


def _put_centered_text_xy(canvas: np.ndarray, text: str, center_x: int, center_y: int, font_scale: float, color: tuple[int, int, int], thickness: int = 1):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.putText(
        canvas,
        text,
        (int(center_x - tw / 2), int(center_y + th / 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def main():
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "results/external_benchmark/visual_full_pipeline_horizontal"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = _read_manifest(repo_root)
    metrics = _read_metrics(repo_root)
    panel_size = 176
    gap = 8
    left_label_w = 88
    header_h = 30
    cols = ["Image", "GT"] + [name for name, _pred_root, _csv in MODEL_SPECS]
    n_cols = len(cols)
    n_rows = len(SAMPLES)

    width = left_label_w + n_cols * panel_size + (n_cols - 1) * gap
    row_h = panel_size
    height = header_h + n_rows * row_h + (n_rows - 1) * gap
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    for col_idx, col_name in enumerate(cols):
        x = left_label_w + col_idx * (panel_size + gap)
        _put_centered_text(canvas, col_name, x + panel_size // 2, 22, 0.48, (20, 20, 20), thickness=1)

    selected_rows = []
    for row_idx, (source, sample_id) in enumerate(SAMPLES):
        row = manifest[sample_id]
        image_bgr = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(row["image_path"])
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]
        gt_mask = _load_mask(Path(row["mask_path"]), (w, h))

        y = header_h + row_idx * (row_h + gap)
        _put_centered_text_xy(canvas, source, left_label_w // 2, y + panel_size // 2, 0.42, (35, 35, 35), thickness=1)

        panels = [_fit_square(image_rgb, panel_size), _gt_panel(image_rgb, gt_mask, panel_size)]
        for model_name, pred_root, _csv_path in MODEL_SPECS:
            pred_path = repo_root / pred_root / source / f"{sample_id}.png"
            pred_mask = _load_mask(pred_path, (w, h))
            panels.append(_prediction_panel(image_rgb, pred_mask, gt_mask, panel_size))

        for col_idx, panel in enumerate(panels):
            x = left_label_w + col_idx * (panel_size + gap)
            canvas[y:y + panel_size, x:x + panel_size] = panel

        selected = {"source": source, "id": sample_id}
        for model_name, _pred_root, _csv_path in MODEL_SPECS:
            selected[f"{model_name}_dice"] = f"{float(metrics[model_name][sample_id]['dice']):.4f}"
        selected_rows.append(selected)

    out_path = out_dir / "full_pipeline_three_examples_all_models.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    fieldnames = ["source", "id"] + [f"{name}_dice" for name, _pred_root, _csv_path in MODEL_SPECS]
    with (out_dir / "selected_samples.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected_rows)

    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
