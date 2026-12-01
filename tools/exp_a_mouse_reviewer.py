import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


BUTTONS = [
    ("accept_medsam", "1 MedSAM good"),
    ("manual_mask", "2 Manual mask"),
    ("override_box_then_medsam", "3 Redraw box"),
    ("uncertain", "4 Uncertain"),
    ("reject", "5 Reject"),
]

KEY_TO_DECISION = {
    ord("1"): "accept_medsam",
    ord("m"): "manual_mask",
    ord("M"): "manual_mask",
    ord("2"): "manual_mask",
    ord("b"): "override_box_then_medsam",
    ord("B"): "override_box_then_medsam",
    ord("3"): "override_box_then_medsam",
    ord("u"): "uncertain",
    ord("U"): "uncertain",
    ord("4"): "uncertain",
    ord("r"): "reject",
    ord("R"): "reject",
    ord("n"): "reject",
    ord("N"): "reject",
    ord("5"): "reject",
}


def _read_csv(path: Path) -> tuple[list[dict], list[str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    return rows, fields


def _write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _resolve_path(path_text: str, anchor: Path) -> Path:
    text = str(path_text or "").strip()
    if not text:
        return Path("")
    p = Path(text)
    if p.is_absolute():
        return p
    candidates = [Path.cwd() / p, anchor.parent / p, anchor.parent.parent / p]
    for c in candidates:
        if c.exists():
            return c
    return Path.cwd() / p


def _to_float(text: str, default: float = 0.0) -> float:
    try:
        return float(text)
    except Exception:
        return float(default)


class ExpAMouseReviewer:
    def __init__(
        self,
        rows: list[dict],
        fields: list[str],
        output_csv: Path,
        max_width: int,
        max_height: int,
    ):
        self.rows = rows
        self.fields = fields
        self.output_csv = output_csv
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self.index = 0
        self.window = "Exp A Hardcase Mouse Reviewer"
        self.button_rects: list[tuple[int, int, int, int, str]] = []
        self.current_display: np.ndarray | None = None
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self._on_mouse)

    def _save(self):
        _write_csv(self.output_csv, self.rows, self.fields)
        print(f"[saved] {self._counts_text()} -> {self.output_csv}")

    def _counts_text(self) -> str:
        counts = {decision: 0 for decision, _ in BUTTONS}
        pending = 0
        for row in self.rows:
            d = str(row.get("decision", "")).strip()
            if d in counts:
                counts[d] += 1
            else:
                pending += 1
        parts = [f"{k}={v}" for k, v in counts.items()]
        parts.append(f"pending={pending}")
        return " ".join(parts)

    def _set_decision(self, decision: str):
        row = self.rows[self.index]
        row["decision"] = decision
        if "chosen_label" in row:
            if decision == "accept_medsam":
                row["chosen_label"] = "medsam"
            elif decision == "manual_mask":
                row["chosen_label"] = "manual_mask"
            elif decision == "override_box_then_medsam":
                row["chosen_label"] = "manual_box"
            else:
                row["chosen_label"] = ""
        self._save()
        if self.index < len(self.rows) - 1:
            self.index += 1

    def _on_mouse(self, event, x, y, flags, param):  # noqa: ARG002
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for x1, y1, x2, y2, decision in self.button_rects:
            if x1 <= x <= x2 and y1 <= y <= y2:
                self._set_decision(decision)
                return

    def _load_panel(self, row: dict) -> np.ndarray:
        panel_path = _resolve_path(str(row.get("panel_path", "")), self.output_csv)
        panel = cv2.imread(str(panel_path), cv2.IMREAD_COLOR) if panel_path else None
        if panel is not None:
            return panel

        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.putText(canvas, "Panel not found", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        cv2.putText(canvas, str(panel_path)[:160], (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        return canvas

    def _button_color(self, decision: str, current: str) -> tuple[int, int, int]:
        if decision == current:
            return (38, 145, 44)
        if decision == "reject":
            return (55, 55, 170)
        if decision == "uncertain":
            return (70, 120, 170)
        if decision == "override_box_then_medsam":
            return (160, 110, 40)
        if decision == "manual_mask":
            return (140, 80, 150)
        return (55, 135, 80)

    def _render(self):
        row = self.rows[self.index]
        panel = self._load_panel(row)
        h, w = panel.shape[:2]
        scale = min(self.max_width / max(w, 1), (self.max_height - 145) / max(h, 1), 1.0)
        scale = max(scale, 1e-6)
        panel_disp = cv2.resize(panel, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

        canvas_h = panel_disp.shape[0] + 145
        canvas_w = max(panel_disp.shape[1], 1180)
        canvas = np.full((canvas_h, canvas_w, 3), 32, dtype=np.uint8)
        canvas[: panel_disp.shape[0], : panel_disp.shape[1]] = panel_disp

        y0 = panel_disp.shape[0] + 8
        sid = str(row.get("id", "")).strip()
        src = str(row.get("source", "")).strip()
        decision = str(row.get("decision", "")).strip() or "-"
        q = _to_float(str(row.get("medsam_quality", "")))
        iom = _to_float(str(row.get("iou_ours_medsam", "")))
        ios = _to_float(str(row.get("iou_ours_sanet", "")))
        score = _to_float(str(row.get("priority_score", "")))
        header = (
            f"{self.index + 1}/{len(self.rows)}  id={sid}  source={src}  "
            f"decision={decision}  score={score:.3f}  medsam_q={q:.3f}  "
            f"IoU(ours,medsam)={iom:.2f}  IoU(ours,sanet)={ios:.2f}"
        )
        cv2.putText(canvas, header, (12, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "Look for: correct lesion region, complete fill/no holes, clean boundary, no specular/reflection/background leakage.",
            (12, y0 + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (210, 230, 255),
            1,
            cv2.LINE_AA,
        )

        self.button_rects = []
        x = 12
        y = y0 + 68
        bw = 220
        bh = 42
        gap = 10
        for dec, label in BUTTONS:
            x1, y1, x2, y2 = x, y, x + bw, y + bh
            color = self._button_color(dec, decision)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (230, 230, 230), 1)
            cv2.putText(canvas, label, (x1 + 10, y1 + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
            self.button_rects.append((x1, y1, x2, y2, dec))
            x += bw + gap

        footer = "Keys: 1/2/3/4/5 or m/b/u/r, space/right=next, left=prev, c=clear, s=save, q/esc=save&quit"
        cv2.putText(canvas, footer, (12, y0 + 128), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)
        self.current_display = canvas
        cv2.imshow(self.window, canvas)

    def run(self):
        if not self.rows:
            print("No rows to review.")
            return
        while True:
            self._render()
            key = cv2.waitKeyEx(30)
            if key < 0:
                continue
            if key in KEY_TO_DECISION:
                self._set_decision(KEY_TO_DECISION[key])
            elif key in (ord("c"), ord("C")):
                self.rows[self.index]["decision"] = ""
                if "chosen_label" in self.rows[self.index]:
                    self.rows[self.index]["chosen_label"] = ""
                self._save()
            elif key in (ord("s"), ord("S")):
                self._save()
            elif key in (ord("q"), ord("Q"), 27):
                self._save()
                break
            elif key in (2555904, ord("d"), ord("D"), 32):
                self.index = min(len(self.rows) - 1, self.index + 1)
            elif key in (2424832, ord("a"), ord("A")):
                self.index = max(0, self.index - 1)
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="Mouse-based reviewer for Exp A hardcase candidates.")
    p.add_argument("--template-csv", type=str, required=True)
    p.add_argument("--output-csv", type=str, default="")
    p.add_argument("--max-display-width", type=int, default=1700)
    p.add_argument("--max-display-height", type=int, default=980)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--start-from-first-pending", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    template_csv = Path(args.template_csv)
    output_csv = Path(args.output_csv) if str(args.output_csv).strip() else template_csv.with_name("hardcase_review_mouse.csv")
    rows, fields = _read_csv(template_csv)
    if "decision" not in fields:
        fields.append("decision")
        for row in rows:
            row["decision"] = ""
    if "chosen_label" not in fields:
        fields.append("chosen_label")
        for row in rows:
            row["chosen_label"] = ""

    if output_csv.exists():
        old_rows, _ = _read_csv(output_csv)
        old_by_id = {str(r.get("id", "")).strip(): r for r in old_rows}
        for row in rows:
            old = old_by_id.get(str(row.get("id", "")).strip())
            if old is None:
                continue
            row["decision"] = str(old.get("decision", row.get("decision", ""))).strip()
            row["chosen_label"] = str(old.get("chosen_label", row.get("chosen_label", ""))).strip()
            if "notes" in row:
                row["notes"] = str(old.get("notes", row.get("notes", ""))).strip()

    reviewer = ExpAMouseReviewer(rows, fields, output_csv, args.max_display_width, args.max_display_height)
    if args.start_from_first_pending:
        for i, row in enumerate(rows):
            if not str(row.get("decision", "")).strip():
                reviewer.index = i
                break
    else:
        reviewer.index = max(0, min(len(rows) - 1, int(args.start_index)))
    reviewer.run()


if __name__ == "__main__":
    main()
