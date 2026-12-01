import csv
import json
from pathlib import Path

import build_expanded_main_comparison_outputs as viz


MODEL_SPECS = [
    ("U-Net", "results/external_benchmark/unet/report.json", "results/external_benchmark/unet/per_sample.csv", "results/external_benchmark/unet/preds"),
    ("U-Net++", "results/external_benchmark/unetpp/report.json", "results/external_benchmark/unetpp/per_sample.csv", "results/external_benchmark/unetpp/preds"),
    ("DeepLabV3+ (public)", "results/public_weight_baselines/hf_deeplabv3plus_polyp/report.json", "results/public_weight_baselines/hf_deeplabv3plus_polyp/per_sample.csv", "results/public_weight_baselines/hf_deeplabv3plus_polyp/preds"),
    ("PraNet", "results/external_benchmark/pranet/report.json", "results/external_benchmark/pranet/per_sample.csv", "results/external_benchmark/pranet/preds"),
    ("TransUNet", "results/external_benchmark/transunet/report.json", "results/external_benchmark/transunet/per_sample.csv", "results/external_benchmark/transunet/preds"),
    ("SAM-ViT-B", "results/external_benchmark/sam_vit_b_box/report.json", "results/external_benchmark/sam_vit_b_box/per_sample.csv", "results/external_benchmark/sam_vit_b_box/preds"),
    ("MobileSAM", "results/external_benchmark/mobile_sam_box/report.json", "results/external_benchmark/mobile_sam_box/per_sample.csv", "results/external_benchmark/mobile_sam_box/preds"),
    ("Ours", "results/external_benchmark/ours_full_pipeline/report.json", "results/external_benchmark/ours_full_pipeline/per_sample.csv", "results/external_benchmark/ours_full_pipeline/preds"),
]

METRICS = viz.METRICS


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


def _write_tex(path: Path, rows: list[dict]):
    metric_names = [m[0] for m in METRICS]
    best = {}
    for metric in metric_names:
        vals = [r[metric] for r in rows]
        best[metric] = min(vals) if metric in {"MAE", "HD95"} else max(vals)

    def fmt(row: dict, metric: str) -> str:
        value = row[metric]
        text = f"{value:.4f}"
        if abs(value - best[metric]) < 5e-5:
            return f"\\textbf{{{text}}}"
        return text

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Partial strict public-checkpoint comparison on the external test set. DeepLabV3+ is the verified public polyp checkpoint newly added to the retained comparison.}",
        "\\label{tab:strict_public_partial_main_comparison}",
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Model & Dice & IoU & Precision & Recall & MAE & Boundary-F1 & HD95 \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['Model']} & {fmt(row, 'Dice')} & {fmt(row, 'IoU')} & {fmt(row, 'Precision')} & "
            f"{fmt(row, 'Recall')} & {fmt(row, 'MAE')} & {fmt(row, 'Boundary-F1')} & {fmt(row, 'HD95')} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "results/main_comparison_strict_public_partial"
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
    _write_csv(out_dir / "strict_public_partial_main_comparison_overall.csv", rows, fields)
    _write_md(out_dir / "strict_public_partial_main_comparison_overall.md", rows, fields)
    _write_tex(out_dir / "strict_public_partial_main_comparison_overall.tex", rows)

    viz.MODEL_SPECS = MODEL_SPECS
    viz._make_figure(repo_root, out_dir / "strict_public_partial_main_comparison_three_examples.png")

    print(f"[saved] {out_dir / 'strict_public_partial_main_comparison_overall.md'}")
    print(f"[saved] {out_dir / 'strict_public_partial_main_comparison_overall.tex'}")
    print(f"[saved] {out_dir / 'strict_public_partial_main_comparison_three_examples.png'}")


if __name__ == "__main__":
    main()
