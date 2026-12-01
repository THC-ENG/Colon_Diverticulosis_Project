import csv
from pathlib import Path

import cv2
import numpy as np


SAMPLES = [
    ("CVC-300", "cvc300_0058"),
    ("CVC-ColonDB", "colondb_0266"),
    ("ETIS", "etis_0170"),
]

STAGES = [
    ("lsmall_only", "results/sanet_data_ablation/lsmall_only/preds"),
    ("flywheel", "results/external_benchmark/sanet/preds"),
]


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _resolve(path_text: str, repo_root: Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else repo_root / path


def _read_manifest(repo_root: Path) -> dict[str, dict]:
    rows = _read_csv(repo_root / "data/joint_polyp_v1/manifest/samples_v1.csv")
    manifest = {}
    for row in rows:
        if row.get("subset") != "external":
            continue
        row = dict(row)
        row["image_path"] = str(_resolve(row["image_path"], repo_root))
        row["mask_path"] = str(_resolve(row["mask_path"], repo_root))
        manifest[row["id"]] = row
    return manifest


def _load_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape[:2] != (size[1], size[0]):
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8)


def _render_panel(
    image_rgb: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    panel_size: int,
) -> np.ndarray:
    h0, w0 = image_rgb.shape[:2]
    scale = min(panel_size / max(h0, w0), 1.0)
    w = int(round(w0 * scale))
    h = int(round(h0 * scale))

    image = cv2.resize(image_rgb, (w, h), interpolation=cv2.INTER_AREA)
    pred = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    gt = cv2.resize(gt_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    overlay = image.copy()
    cyan = np.array([0, 194, 255], dtype=np.uint8)
    overlay[pred > 0] = (0.48 * overlay[pred > 0] + 0.52 * cyan).astype(np.uint8)

    canvas = np.full((panel_size, panel_size, 3), 255, dtype=np.uint8)
    x0 = (panel_size - w) // 2
    y0 = (panel_size - h) // 2
    canvas[y0:y0 + h, x0:x0 + w] = overlay

    contours, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas[y0:y0 + h, x0:x0 + w], contours, -1, (76, 220, 96), 2)
    return canvas


def main():
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "results/sanet_data_ablation/latex_assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = _read_manifest(repo_root)
    panel_size = 320
    gap = 12
    rows = len(STAGES)
    cols = len(SAMPLES)
    canvas = np.full(
        (rows * panel_size + (rows - 1) * gap, cols * panel_size + (cols - 1) * gap, 3),
        255,
        dtype=np.uint8,
    )

    selected_rows = []
    for col, (source, sample_id) in enumerate(SAMPLES):
        row = manifest[sample_id]
        image_bgr = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(row["image_path"])
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]
        gt_mask = _load_mask(Path(row["mask_path"]), (w, h))

        for row_idx, (_stage_name, pred_root) in enumerate(STAGES):
            pred_path = repo_root / pred_root / source / f"{sample_id}.png"
            pred_mask = _load_mask(pred_path, (w, h))
            panel = _render_panel(image_rgb, pred_mask, gt_mask, panel_size)
            y = row_idx * (panel_size + gap)
            x = col * (panel_size + gap)
            canvas[y:y + panel_size, x:x + panel_size] = panel

        selected_rows.append({"source": source, "id": sample_id})

    out_path = out_dir / "sanet_three_case_plain.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    with (out_dir / "sanet_three_case_selected_samples.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "id"])
        writer.writeheader()
        writer.writerows(selected_rows)

    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
