"""Compression curves: how much of the teacher a student keeps as it gets smaller (capacity sweep) or sees fewer
unlabeled images (data sweep). Reads results/metrics<tag>_s<seed>.json and boot<tag>_s<seed>.pt written by
scripts/evaluate.py for each sweep run (scripts/run_sweep.sh does both). The full-size ResNet-18 point is the main
run (tag ""). Writes results/sweep_s<seed>.csv and results/figures/sweep_s<seed>.png.

Usage: uv run python scripts/sweep.py [--seed 0] [--arm A]
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from medical_vlm_distillation.data import FINDINGS, ROOT
from medical_vlm_distillation.evaluate import ci
from medical_vlm_distillation.student import ARCHS, DEFAULT_ARCH, make_student

RES = ROOT / "results"
TEACHER = "Teacher (CheXzero)"
LABELS = {"A": "A: embedding", "B": "B: score", "AB": "A+B"}
COLORS = {"A": "#eb6834", "B": "#1baf7a", "AB": "#eda100"}  # same as scripts/figures.py
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SHORT = {"mobilenet_v3_small": "MNv3-S", "mobilenet_v3_large": "MNv3-L", "resnet18": "R18", "resnet34": "R34"}
FULL_N = 78025


def params_m(arch: str) -> float:
    return sum(p.numel() for p in make_student(512, arch).parameters()) / 1e6


def point(tag: str, seed: int, model: str) -> dict | None:
    """One sweep point: macro AUROCs with 95% CIs, teacher reference values, retrieval, agreement."""
    mpath, bpath = RES / f"metrics{tag}_s{seed}.json", RES / f"boot{tag}_s{seed}.pt"
    if not mpath.exists() or not bpath.exists():
        return None
    meta = json.loads(mpath.read_text())
    if model not in meta["point"]:
        return None
    boots = torch.load(bpath, weights_only=False)
    held = [FINDINGS.index(f) for f in meta["held_out"]]
    groups = {"NIH all 14": ("test", list(range(14))), "NIH held-out": ("test", held), "IU-Xray": ("iu", None)}
    r = {}
    for name, (split, idx) in groups.items():
        pt = np.array(meta["point" if split == "test" else "point_iu"][model])
        pt_t = np.array(meta["point" if split == "test" else "point_iu"][TEACHER])
        b = boots[split][model]
        idx = idx if idx is not None else list(range(len(pt)))
        lo, hi = ci(b[:, idx].mean(1))
        r[name] = (pt[idx].mean(), lo, hi)
        r[f"{name} teacher"] = pt_t[idx].mean()
    ret = meta.get("retrieval_iu", {})
    r["IU R@10"] = ret.get(model, {}).get("R@10", np.nan)
    r["IU R@10 teacher"] = ret.get(TEACHER, {}).get("R@10", np.nan)
    r["cosine to teacher"] = meta.get("agreement", {}).get(model, {}).get("cosine to teacher emb (mean)", np.nan)
    r["config"] = meta.get("runs", {}).get(model, {})
    return r


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arm", default="A", choices=list(LABELS))
    a = p.parse_args()
    seed, arm, model = a.seed, a.arm, LABELS[a.arm]

    # (sweep, x value, x label, tag); the main run is the ResNet-18 / full-data point of both sweeps.
    specs = []
    for arch in ARCHS:
        n = params_m(arch)
        specs.append(("capacity", n, f"{SHORT[arch]}\n{n:.1f}M", "" if arch == DEFAULT_ARCH else f"_{arch}"))
    sizes = sorted({int(f.name.split("_n")[1].split("_")[0]) for f in RES.glob(f"metrics_n*_s{seed}.json")})
    specs += [("data", n, f"{n // 1000}k", f"_n{n}") for n in sizes] + [("data", FULL_N, "78k (all)", "")]

    rows, pts = [], []
    for sweep, x, label, tag in specs:
        r = point(tag, seed, model)
        if r is None:
            print(f"skip {sweep} {label}: no results for tag {tag!r} (run scripts/run_sweep.sh)")
            continue
        pts.append((sweep, x, label, r))
        xcol = "params (M)" if sweep == "capacity" else "images"
        row = {"sweep": sweep, "student": label.replace("\n", " "), xcol: x}
        for name in ("NIH all 14", "NIH held-out", "IU-Xray"):
            v, lo, hi = r[name]
            row[name] = f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
            row[f"{name} retention"] = f"{v / r[f'{name} teacher']:.3f}"
        row["IU R@10"] = f"{r['IU R@10']:.3f}"
        row["cosine to teacher"] = f"{r['cosine to teacher']:.3f}"
        row["steps"] = r["config"].get("steps")
        rows.append(row)
    if not rows:
        return
    t = pd.DataFrame(rows)
    cols = ["sweep", "student", "params (M)", "images"]
    t = t[[c for c in cols if c in t] + [c for c in t if c not in cols]]
    t["params (M)"] = t["params (M)"].map(lambda v: f"{v:.1f}" if pd.notna(v) else "")
    t["images"] = t["images"].map(lambda v: f"{int(v)}" if pd.notna(v) else "")
    t.to_csv(RES / f"sweep_s{seed}.csv", index=False)
    print(t.to_markdown(index=False))
    plot(pts, seed, arm, model)


def plot(pts: list, seed: int, arm: str, model: str) -> None:
    metrics = ["NIH all 14", "NIH held-out", "IU-Xray", "IU R@10"]
    sweeps = [s for s in ("capacity", "data") if any(p[0] == s for p in pts)]
    fig, axes = plt.subplots(len(sweeps), len(metrics), figsize=(10, 2.5 * len(sweeps) + 0.4), squeeze=False)
    for i, sweep in enumerate(sweeps):
        sp = sorted((p for p in pts if p[0] == sweep), key=lambda p: p[1])
        xs = np.array([p[1] for p in sp])
        for j, m in enumerate(metrics):
            ax = axes[i, j]
            if m == "IU R@10":
                ys = np.array([p[3][m] for p in sp])
                lo = hi = ys
            else:
                ys, lo, hi = (np.array([p[3][m][k] for p in sp]) for k in range(3))
            ax.axhline(sp[0][3][f"{m} teacher"], color=MUTED, linewidth=1, linestyle="--", zorder=1)
            ax.plot(xs, ys, color=COLORS[arm], linewidth=2, zorder=2)
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o", ms=5, color=COLORS[arm], ecolor=INK,
                        elinewidth=1, capsize=2, markeredgecolor="white", zorder=3)  # fmt: skip
            ax.set_xscale("log")
            ax.set_xticks(xs, [p[2] for p in sp], fontsize=7)
            ax.minorticks_off()
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(MUTED)
            ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=7)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(m if m == "IU R@10" else f"{m} macro AUROC", fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel("macro AUROC (95% CI)", fontsize=8, color=INK)
            elif m == "IU R@10":
                ax.set_ylabel("recall@10", fontsize=8, color=INK)
            ax.set_xlabel("student image encoder (log params)" if sweep == "capacity"
                          else "unlabeled training images (log), same steps", fontsize=7, color=MUTED)  # fmt: skip
    handles = [plt.Line2D([], [], color=MUTED, linestyle="--", label="teacher (CheXzero, 87.8M)"),
               plt.Line2D([], [], color=COLORS[arm], marker="o", linewidth=2, label=f"{model} student")]  # fmt: skip
    fig.legend(handles=handles, fontsize=7, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = RES / "figures" / f"sweep_s{seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=250)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
