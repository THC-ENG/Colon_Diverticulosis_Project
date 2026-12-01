"""Recompute descriptive revision evidence from archived, single-seed artifacts."""

import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/flywheel_full_manual_bridge_1500"
OUT = ROOT / "reports/neurocomputing_revision/analysis"
FIG = OUT / "figures"
METRICS = ("dice", "iou", "precision", "recall", "mae", "boundary_f1", "hd95")
INPUTS = set()


def read_csv(path):
    path = Path(path)
    INPUTS.add(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    path = Path(path)
    INPUTS.add(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def indexed(rows):
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate IDs in input")
    return result


def save_figure(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    manifest = read_csv(RUN / "manifest_fixed_val.csv")
    metadata = indexed(manifest)
    external_ids = {row["id"] for row in manifest if row["subset"] == "external"}
    assert len(external_ids) == 932
    write_csv("split_counts.csv", [
        {"subset": key[0], "split": key[1], "source": key[2], "center": key[3], "n": count}
        for key, count in sorted(Counter(
            (row["subset"], row["split"], row["source"], row["center"]) for row in manifest
        ).items())
    ])

    paths = {
        "L": RUN / "ab_no_edge_progression_20260625/lsmall_only_no_edge_external_eval",
        "R1": RUN / "ab_no_edge_progression_20260625/lsmall_r1_no_edge_external_eval",
        "R1R2": RUN / "ab_edge_distill_20260624/no_edge_external_eval",
    }
    predictions, summary_rows = {}, []
    group_order = ["Overall", "CVC-300", "CVC-ColonDB", "ETIS", "PolypGen", "C5", "C6"]
    for label, folder in paths.items():
        rows = indexed(read_json(folder / "per_sample.json"))
        report = read_json(folder / "report.json")
        assert set(rows) == external_ids, (label, "incomplete external coverage")
        predictions[label] = rows
        for metric in METRICS:
            actual = np.mean([float(row[metric]) for row in rows.values()])
            assert abs(actual - report[f"{metric}_mean"]) < 1e-6, (label, metric)
        for group in group_order:
            selected = [row for sid, row in rows.items()
                        if group == "Overall" or metadata[sid]["source"] == group
                        or metadata[sid]["center"] == group]
            summary_rows.append({
                "setting": label, "group": group, "n": len(selected),
                **{metric: float(np.mean([float(row[metric]) for row in selected])) for metric in METRICS},
            })
    write_csv("historical_metrics.csv", summary_rows)
    lookup = {(row["setting"], row["group"]): row for row in summary_rows}

    deltas, per_image = [], []
    for sid in sorted(external_ids):
        per_image.append({
            "id": sid, "source": metadata[sid]["source"], "center": metadata[sid]["center"],
            **{f"{label}_{metric}": rows[sid][metric]
               for label, rows in predictions.items() for metric in METRICS},
            "dice_delta_r2_minus_r1": predictions["R1R2"][sid]["dice"] - predictions["R1"][sid]["dice"],
        })
    write_csv("paired_external_metrics.csv", per_image)
    for group in group_order:
        ids = [row["id"] for row in per_image if group == "Overall" or row["source"] == group or row["center"] == group]
        for left, right in [("L", "R1"), ("R1", "R1R2")]:
            for metric in METRICS:
                difference = np.array([predictions[right][sid][metric] - predictions[left][sid][metric] for sid in ids])
                deltas.append({
                    "comparison": f"{right}_minus_{left}", "group": group, "metric": metric, "n": len(ids),
                    "mean_delta": float(difference.mean()),
                    "median_delta": float(np.median(difference)),
                    "positive": int((difference > 1e-8).sum()),
                    "negative": int((difference < -1e-8).sum()),
                    "ties": int((np.abs(difference) <= 1e-8).sum()),
                })
    write_csv("paired_differences.csv", deltas)

    ledger = read_csv(ROOT / "runs/online_box/ledger.csv")
    events = read_csv(ROOT / "runs/online_box/review_events.csv")
    final = read_csv(RUN / "student_manifest_final_sdf_smooth.csv")
    final_ids = {r: {row["id"] for row in final if row["round_id"] == str(r)} for r in [1, 2]}
    review_paths = {
        1: RUN / "round1/manual_rerescreen500/reviewed_500.csv",
        2: RUN / "round2/manual_review_sdf_v3/reviewed_1000.csv",
    }
    candidate_sets, workflow, distribution, source_mix, checks = {}, [], [], [], {}
    review_by_round = {}
    for round_id in [1, 2]:
        tag = f"r{round_id}"
        review = read_csv(review_paths[round_id])
        review_by_round[round_id] = review
        candidates = read_csv(RUN / f"round{round_id}/pseudo/pseudo_quality.csv")
        candidate_sets[round_id] = set(indexed(candidates))
        assert candidate_sets[round_id] == set(indexed(review))
        boxes = read_json(ROOT / f"runs/online_box/round{round_id}_boxes.json")
        scores = read_csv(RUN / f"round{round_id}/pseudo/candidate_scores.csv")
        first_pass = [row for row in scores if row["refine_stage"] == "pass1"]
        exact_boxes = sum(ast.literal_eval(row["prompt_box"]) == boxes[row["id"]] for row in first_pass)
        round_events = [row for row in events if row["round_tag"] == tag]
        edits = {row["id"]: row for row in round_events if row["decision"] == "override_box"}
        event_matches = sum(boxes[sid] == [float(edits[sid][k]) for k in ("x0", "y0", "x1", "y1")] for sid in boxes)
        assert exact_boxes == len(first_pass) and event_matches == len(boxes)
        assert final_ids[round_id] <= {row["id"] for row in review if row["decision"] == "pass"}
        decisions = Counter(row["decision"] for row in review)
        workflow.append({
            "round": round_id,
            "box_stage_assigned": sum(row["round_tag"] == tag for row in ledger),
            "box_stage_decisions": len(round_events),
            "box_override": len(edits),
            "box_reject": sum(row["decision"] == "reject" for row in round_events),
            "candidates": len(candidates), "mask_review_listed": len(review),
            "mask_review_decided": len(review) - decisions[""],
            "mask_review_pass": decisions["pass"], "mask_review_reject": decisions["reject"],
            "mask_review_pending": decisions[""], "accepted": len(final_ids[round_id]),
            "acceptance_rate": len(final_ids[round_id]) / len(candidates),
        })
        checks[f"round{round_id}"] = {
            "first_pass_rows": len(first_pass), "first_pass_box_matches": exact_boxes,
            "box_event_matches": event_matches, "final_prompt_modes": dict(Counter(row["prompt_source"] for row in candidates)),
            "pending_mask_ids": [row["id"] for row in review if not row["decision"]],
            "review_reasons_present": sum(bool(row["reason"]) for row in review),
        }
        groups = {
            "all_candidates": review,
            "human_pass": [row for row in review if row["decision"] == "pass"],
            "human_reject": [row for row in review if row["decision"] == "reject"],
            "final_ids_at_review_stage": [row for row in review if row["id"] in final_ids[round_id]],
        }
        for name, selected in groups.items():
            for metric in ("quality_post", "boundary_quality", "edge_quality", "consistency_iou"):
                values = np.array([float(row[metric]) for row in selected])
                distribution.append({
                    "round": round_id, "group": name, "metric": metric, "n": len(values),
                    "mean": float(values.mean()), "median": float(np.median(values)),
                    "q25": float(np.quantile(values, .25)), "q75": float(np.quantile(values, .75)),
                    "min": float(values.min()), "max": float(values.max()),
                })
            for source in ("Kvasir-SEG", "CVC-ClinicDB", "PolypGen"):
                source_mix.append({"round": round_id, "group": name, "source": source,
                                   "n": sum(row["source"] == source for row in selected)})
    assert not (candidate_sets[1] & candidate_sets[2])
    assert not ((candidate_sets[1] | candidate_sets[2]) & external_ids)
    checks["r1_r2_id_overlap"] = 0
    checks["candidate_external_id_overlap"] = 0
    checks["all_historical_predictions_cover_same_932_ids"] = True
    checks["historical_summary_recomputed_from_per_image_values"] = True
    checks["human_review_is_not_dense_ground_truth"] = True
    write_csv("workflow_counts.csv", workflow)
    write_csv("review_score_distributions.csv", distribution)
    write_csv("source_composition.csv", source_mix)
    write_json("verified_checks.json", checks)

    # Exact bytes can establish a duplicate, but cannot establish patient independence.
    by_hash = defaultdict(list)
    for row in manifest:
        image_path = ROOT / row["image_path"].replace("\\", "/")
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        by_hash[digest].append(row)
    duplicates = []
    for digest, rows in by_hash.items():
        if len(rows) < 2:
            continue
        mask_hashes = {
            hashlib.sha256((ROOT / row["mask_path"].replace("\\", "/")).read_bytes()).hexdigest()
            for row in rows if row["mask_path"]
        }
        duplicates.append({
            "sha256": digest, "ids": "|".join(row["id"] for row in rows),
            "subsets": "|".join(row["subset"] for row in rows),
            "splits": "|".join(row["split"] for row in rows),
            "distinct_mask_file_hashes": len(mask_hashes),
        })
    write_csv("image_hash_inventory.csv", [
        {"id": row["id"], "subset": row["subset"], "split": row["split"], "image_sha256": digest}
        for digest, rows in sorted(by_hash.items()) for row in rows
    ])
    external_groups = [rows for rows in by_hash.values() if rows[0]["subset"] == "external"]
    sensitivity = []
    for label, rows in predictions.items():
        for group in group_order:
            clusters = [cluster for cluster in external_groups
                        if group == "Overall" or cluster[0]["source"] == group
                        or cluster[0]["center"] == group]
            sensitivity.append({
                "setting": label, "group": group, "unique_image_groups": len(clusters),
                **{metric: float(np.mean([
                    np.mean([rows[item["id"]][metric] for item in cluster]) for cluster in clusters
                ])) for metric in METRICS},
            })
    write_csv("duplicate_group_weighted_metrics.csv", sensitivity)
    write_json("exact_image_duplicate_groups.json", duplicates)
    write_json("image_inventory_summary.json", {
        "images_hashed": len(manifest), "unique_byte_hashes": len(by_hash),
        "duplicate_groups": len(duplicates),
        "external_unique_byte_hashes": len(external_groups),
        "cross_partition_duplicate_groups": sum(
            len({row["subset"] + "/" + row["split"] for row in rows}) > 1
            for rows in by_hash.values()),
        "duplicate_groups_with_different_mask_file_hashes": sum(
            row["distinct_mask_file_hashes"] > 1 for row in duplicates),
        "scope": "Exact file bytes only. Re-encoding, near-duplicate frames and patient identity remain unverified.",
    })

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5), constrained_layout=True)
    colors = ["#667d92", "#167d8d", "#c56d36"]
    for ax, metric, title in zip(axes, ("dice", "boundary_f1"), ("Dice", "Boundary F1")):
        x = np.arange(6)
        for offset, label, color in zip((-.24, 0, .24), paths, colors):
            vals = [lookup[(label, group)][metric] for group in group_order[1:]]
            ax.plot(x + offset, vals, "o", label=label, color=color, markersize=6)
        ax.set_xticks(x, ["CVC-300", "ColonDB", "ETIS", "PG all", "PG C5", "PG C6"], rotation=25)
        ax.set_ylabel(title)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(ncol=3, loc="upper right", fontsize=8)
    save_figure(fig, "historical_by_domain")

    fig, ax = plt.subplots(figsize=(7.2, 3.5), constrained_layout=True)
    metric_labels = ["Dice", "IoU", "Precision", "Recall", "Boundary F1"]
    for label, color in zip(("R1", "R1R2"), colors[1:]):
        vals = [100 * (lookup[(label, "Overall")][metric] - lookup[("L", "Overall")][metric])
                for metric in ("dice", "iou", "precision", "recall", "boundary_f1")]
        offset = -.17 if label == "R1" else .17
        bars = ax.bar(np.arange(5) + offset, vals, width=.34, label=f"{label} vs L", color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
    ax.axhline(0, color="#555", lw=.7)
    ax.set_xticks(range(5), metric_labels)
    ax.set_ylabel("Absolute difference (percentage points)")
    ax.legend(frameon=False)
    ax.set_ylim(-2.1, 3.3)
    ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, "historical_overall_changes")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), constrained_layout=True)
    for round_id, ax in zip((1, 2), axes):
        rows = review_by_round[round_id]
        for status, color in zip(("pass", "reject"), ("#167d8d", "#c56d36")):
            values = [float(row["quality_post"]) for row in rows if row["decision"] == status]
            ax.hist(values, bins=np.linspace(.3, .85, 23), density=True,
                    histtype="step", linewidth=1.7, color=color, label=f"Human {status} (n={len(values)})")
        ax.set_title(f"Round {round_id}")
        ax.set_xlabel("Score recorded at human review")
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, "human_review_score_distributions")

    # Tables are generated directly from the CSV source for the local manuscript.
    table_rows = []
    for label in paths:
        row = lookup[(label, "Overall")]
        display = {"L": "Expert only", "R1": "Expert + R1", "R1R2": "Expert + R1 + R2"}[label]
        table_rows.append(display + " & " + " & ".join(f"{row[k]:.4f}" for k in METRICS) + r" \\")
    (OUT / "historical_overall_rows.tex").write_text("\n".join(table_rows) + "\n", encoding="utf-8")
    domain_rows = []
    for group in group_order[1:]:
        domain_rows.append(group + f" & {lookup[('L', group)]['n']}" + " & " + " & ".join(
            f"{lookup[(label, group)]['dice']:.4f}" for label in paths) + " & " +
            f"{100*(lookup[('R1R2',group)]['dice']-lookup[('R1',group)]['dice']):+.2f}" + r" \\")
    (OUT / "historical_domain_rows.tex").write_text("\n".join(domain_rows) + "\n", encoding="utf-8")
    provenance = [{"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "bytes": path.stat().st_size} for path in sorted(INPUTS)]
    write_json("input_provenance.json", provenance)
    write_json("analysis_scope.json", {
        "training_performed": False, "seed": 42,
        "inference": "Existing per-image metrics, no new performance experiment",
        "teacher_training_ids": "Unresolved for archived checkpoints",
        "score_quality_validation": "Human decisions only; reference-mask quality requires recovered mapping",
        "independent_units": "Image IDs verified; patient and sequence grouping unavailable",
    })
    print(json.dumps({"output": str(OUT), "verified_prediction_rows": 3 * len(external_ids),
                      "workflow": workflow, "image_duplicate_groups": len(duplicates)}, indent=2))


if __name__ == "__main__":
    main()
