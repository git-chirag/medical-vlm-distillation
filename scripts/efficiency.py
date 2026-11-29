"""Parameters, fp32 size and latency of the teacher image encoder vs the students: the main ResNet-18 and the
capacity-sweep backbones. The text side is cached, so only image encoders are compared. Writes
results/efficiency.csv."""

import statistics
import time

import pandas as pd
import torch
from torch import nn

from medical_vlm_distillation.data import ROOT
from medical_vlm_distillation.device import DEVICE, device_name, synchronize
from medical_vlm_distillation.student import ARCHS, make_student
from medical_vlm_distillation.teacher import load_teacher

ARCH_NAMES = {
    "mobilenet_v3_small": "MobileNetV3-Small",
    "mobilenet_v3_large": "MobileNetV3-Large",
    "resnet18": "ResNet-18",
    "resnet34": "ResNet-34",
}


@torch.no_grad()
def latency_ms(model: nn.Module, device: str, batch: int, reps: int, blocks: int = 7) -> float:
    """Median over `blocks` timed blocks of `reps` calls: laptop clocks drift, so one block is noisy."""
    model = model.to(device).eval()
    x = torch.randn(batch, 3, 224, 224, device=device)
    for _ in range(5):
        model(x)
    times = []
    for _ in range(blocks):
        synchronize(device)
        t = time.perf_counter()
        for _ in range(reps):
            model(x)
        synchronize(device)
        times.append((time.perf_counter() - t) / reps * 1000)
    return statistics.median(times)


def main() -> None:
    teacher = load_teacher(device="cpu").visual
    models: dict[str, nn.Module] = {"Teacher image encoder (ViT-B/32)": teacher}
    models |= {f"Student ({ARCH_NAMES[a]} + 512-d proj)": make_student(512, a) for a in ARCHS}
    rows = []
    for name, m in models.items():
        n = sum(p.numel() for p in m.parameters())
        r = {"model": name, "params (M)": f"{n / 1e6:.1f}", "fp32 size (MB)": f"{n * 4 / 2**20:.0f}"}
        if DEVICE != "cpu":
            r["GPU ms/img, batch 1"] = f"{latency_ms(m, DEVICE, 1, 200):.2f}"
            r["GPU ms/img, batch 64"] = f"{latency_ms(m, DEVICE, 64, 20) / 64:.3f}"
        r["CPU ms/img, batch 1"] = f"{latency_ms(m, 'cpu', 1, 30):.1f}"
        rows.append(r)
    t = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    t.to_csv(ROOT / "results" / "efficiency.csv", index=False)
    print(f"torch threads {torch.get_num_threads()}, {device_name()}, fp32\n")
    print(t.to_markdown(index=False))


if __name__ == "__main__":
    main()
