"""Exercise the real epoch loop to detect unintended pseudo-label gradients."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import _run_epoch
from utils.losses import FocalWithDiceLoss, StudentCompositeLoss


class IndependentLogits(torch.nn.Module):
    # Independent per-image parameters expose which targets receive gradients.
    def __init__(self):
        super().__init__()
        self.main = torch.nn.Parameter(torch.zeros(2, 1, 8, 8))
        self.aux = torch.nn.Parameter(torch.zeros(2, 1, 8, 8))

    def forward(self, images):
        return {"seg": self.main, "aux": [self.aux]}


def check(mode, pseudo_only=False, pseudo_weight=0.0, epoch=0):
    model = IndependentLogits()
    flags = torch.tensor([0., 0.] if pseudo_only else [1., 0.])
    masks = torch.zeros(2, 1, 8, 8)
    masks[:, :, 2:6, 2:6] = 1
    batch = {"image": torch.zeros_like(masks), "mask": masks,
             "is_labeled": flags, "is_pseudo": 1-flags,
             "pseudo_weight": torch.ones(2), "has_distill_soft": torch.zeros(2),
             "has_distill_edge": torch.zeros(2)}
    args = SimpleNamespace(device="cpu", epochs=100, schedule_milestones="0.35,0.85,0.97",
        use_distill=False, lambda_distill=0., distill_signals="", deep_supervision=True,
        deep_supervision_targets=mode, ds_weight_d2=.4, ds_weight_d3=.2,
        ds_weight_d4=.1, grad_clip_norm=0.)
    criterion = StudentCompositeLoss(lambda_pseudo=pseudo_weight, lambda_edge=0.,
        lambda_distill=0., schedule_milestones=(.35,.85,.97))
    stats = _run_epoch(model, [batch], criterion, FocalWithDiceLoss(),
        torch.optim.SGD(model.parameters(), lr=.1), None, args, True, epoch)
    def norm(param, i):
        return 0. if param.grad is None else float(param.grad[i].abs().sum())
    return {"mode":mode, "pseudo_only":pseudo_only, "lambda_pseudo":pseudo_weight,
            "epoch":epoch, "main_expert_gradient":norm(model.main,0),
            "main_pseudo_gradient":norm(model.main,1),
            "aux_expert_gradient":norm(model.aux,0), "aux_pseudo_gradient":norm(model.aux,1),
            "loss":stats["total"]}


def main():
    torch.set_num_threads(1)
    rows = [check("all"), check("labeled_only"), check("labeled_only", True),
            check("labeled_only", pseudo_weight=.08, epoch=99)]
    assert rows[0]["aux_pseudo_gradient"] > 0, "legacy condition must expose the problem"
    for row in rows[1:3]:
        assert row["main_pseudo_gradient"] == row["aux_pseudo_gradient"] == 0
    assert rows[1]["aux_expert_gradient"] > 0 and rows[1]["main_expert_gradient"] > 0
    assert rows[2]["loss"] == 0
    assert rows[3]["main_pseudo_gradient"] > 0 and rows[3]["aux_pseudo_gradient"] == 0
    result = {"passed": True, "scope": "CPU gradient checks through train._run_epoch; no performance experiment",
              "torch": torch.__version__, "cases": rows}
    out = ROOT / "reports/neurocomputing_revision/protocol_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
