"""Profile a local historical student on synthetic inputs, excluding I/O."""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference_eval import _model_kwargs_from_checkpoint
from models.res_swin_unet import ResSwinUNet


def main():
    checkpoint = ROOT / "runs/flywheel_full_manual_bridge_1500/checkpoints/student_lsmall_r1_sdf_smooth_no_edge.pth"
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    kwargs = _model_kwargs_from_checkpoint(ckpt)
    kwargs["encoder_pretrained"] = False  # Full checkpoint is loaded; never download initialization.
    model = ResSwinUNet(**kwargs)
    model.load_state_dict(ckpt["model"], strict=True)
    if not torch.cuda.is_available():
        raise RuntimeError("This recorded timing protocol requires CUDA")
    device = "cuda"
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = model.to(device).eval()
    x = torch.randn(1, 3, 256, 256, device=device)
    with torch.inference_mode():
        for _ in range(20):
            model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        elapsed = []
        for _ in range(100):
            torch.cuda.synchronize()
            start = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            elapsed.append(1000 * (time.perf_counter() - start))
    result = {
        "scope": "Single-process synthetic forward benchmark; includes all checkpoint-configured heads; excludes I/O, resize, thresholding, display and teacher cost",
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "model_kwargs": kwargs, "parameters": sum(p.numel() for p in model.parameters()),
        "gpu": torch.cuda.get_device_name(), "python": platform.python_version(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "precision": "float32; TF32 disabled; no autocast", "shape": [1,3,256,256],
        "warmup": 20, "timed_forwards": 100,
        "latency_mean_ms": float(np.mean(elapsed)), "latency_median_ms": float(np.median(elapsed)),
        "latency_p95_ms": float(np.quantile(elapsed,.95)),
        "mean_forward_images_per_second": 1000/float(np.mean(elapsed)),
        "peak_allocated_MiB": torch.cuda.max_memory_allocated()/1024**2,
        "end_to_end_or_clinical_latency": False,
    }
    target = ROOT / "reports/neurocomputing_revision/student_profile.json"
    target.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
