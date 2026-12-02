"""Sanity checks on the distillation result: is a student that matches the teacher copying something hard, or is the
teacher's function easy to copy? Each check prints a markdown table and writes results/diagnostics/<name>.csv.

  baseline     1. embedding fidelity vs trivial references: mean-embedding cosine, centered cosine, variance explained
  spectrum     2. PCA spectrum of the teacher's embeddings, and the share of variance inside the prompt span
  metadata     3. NIH test AUROC from age, sex, view position (and follow-up number) alone, no image, vs the teacher
  equivalence  4. paired patient-bootstrap difference student - teacher with TOST equivalence margins, per seed
  agreement    5. finer student-teacher agreement: Spearman of scores, top-5% overlap, kNN-neighbourhood overlap
  checkpoints  6. the same agreement numbers between the pinned teacher and the other released CheXzero checkpoints
  disagreement 17. what the images the student reproduces worst have in common

What each check needs (`uv run python scripts/diagnose.py --checks metadata` runs one; the default runs all and skips
a check whose input is missing):
  data/splits.csv + data/raw/nih/Data_Entry_2017_v2020.csv   scripts/prepare_nih.py (metadata only: scripts/download.sh)
  data/cache/teacher_*.pt                                    scripts/cache_teacher.py
  runs/<arm>_s<seed>/preds.pt                                scripts/run_all.sh
  data/nih_224.npy                                           scripts/prepare_nih.py        (checkpoints, disagreement)
  checkpoints/CheXzero_Models/*.pt                           scripts/download.sh           (checkpoints)
  results/boot_s<seed>.pt, results/metrics_s<seed>.json      scripts/evaluate.py           (IU-Xray rows of equivalence)
Usage: uv run python scripts/diagnose.py [--checks ...] [--seed 0] [--seeds 0 1 2] [--arm A] [--tail 0.02]
"""

import argparse
import json
from functools import cache
from typing import NamedTuple, SupportsFloat

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from medical_vlm_distillation.data import DATA, FINDINGS, NIH_RAW, ROOT, load_metadata, load_splits, open_images
from medical_vlm_distillation.device import DEVICE, empty_cache
from medical_vlm_distillation.diagnostics import (
    compare_groups,
    components_for,
    embedding_fidelity,
    equivalent,
    knn_overlap,
    metadata_features,
    participation_ratio,
    spearman_cols,
    spectrum,
    topk_overlap,
    unit,
    variance_in_span,
)
from medical_vlm_distillation.evaluate import auroc_table, boot_auroc, boot_weights, ci
from medical_vlm_distillation.teacher import (
    CACHE,
    CKPT,
    CKPT_DIR,
    HELD_OUT,
    encode_images,
    load_cache,
    load_teacher,
    prompt_probs,
    text_bank,
)
from medical_vlm_distillation.train import RUNS

OUT = ROOT / "results" / "diagnostics"
RESULTS = ROOT / "results"
TEACHER = "Teacher (CheXzero)"
ARMS = {"supervised": "Supervised", "A": "A: embedding", "B": "B: score", "AB": "A+B"}  # labels as in evaluate.py
SEEN = [i for i, f in enumerate(FINDINGS) if f not in HELD_OUT]
HELD = [i for i, f in enumerate(FINDINGS) if f in HELD_OUT]
GROUPS = {"all 14": list(range(14)), "seen (10)": SEEN, "held-out (4)": HELD}
TOP_FRAC = 0.05  # top-k overlap: the top 5% of images per finding
KNN_K = 10
KNN_QUERIES = 4000  # random test images used as kNN queries (neighbours are searched among all test images)


class Skip(Exception):
    """A check cannot run because an input is missing."""


class Scored(NamedTuple):
    scores: np.ndarray  # (N, 14) P(finding) for the training prompt pair; the supervised head's sigmoid
    emb: torch.Tensor | None  # (N, 512) raw embedding; None for the supervised model


def need(path, hint: str) -> None:
    if not path.exists():
        raise Skip(f"{path.relative_to(ROOT)} is missing ({hint})")


@cache
def splits() -> pd.DataFrame:
    need(DATA / "splits.csv", "scripts/prepare_nih.py")
    return load_splits()


def rows(split: str) -> np.ndarray:
    return np.flatnonzero(splits()["split"] == split)


@cache
def labels_test() -> np.ndarray:
    return splits().loc[rows("test"), FINDINGS].to_numpy()


@cache
def meta() -> pd.DataFrame:
    """NIH table with age, sex, view, follow-up, row-aligned with the image store and splits.csv."""
    need(NIH_RAW / "Data_Entry_2017_v2020.csv", "scripts/download.sh")
    m = load_metadata()
    assert (m["image"].to_numpy() == splits()["image"].to_numpy()).all(), "metadata and splits.csv are misaligned"
    return m


@cache
def teacher_cache() -> dict:
    need(CACHE, "scripts/cache_teacher.py")
    return load_cache()


@cache
def mean_embedding() -> torch.Tensor:
    """Mean of the unit teacher embeddings of the training images (not renormalized)."""
    return unit(teacher_cache()["emb"][rows("train")]).mean(0)


@cache
def weights(n_boot: int) -> np.ndarray:
    return boot_weights(splits().loc[rows("test"), "patient"].to_numpy(), n=n_boot)


def to_scores(emb: torch.Tensor) -> np.ndarray:
    cache_ = teacher_cache()
    return prompt_probs(emb.to(DEVICE), cache_["bank"].to(DEVICE))[:, 0].cpu().numpy()


def student_out(arm: str, seed: int) -> torch.Tensor | None:
    """Raw head outputs of runs/<arm>_s<seed> on the NIH test images, or None if that run does not exist."""
    path = RUNS / f"{arm}_s{seed}" / "preds.pt"
    if not path.exists():
        return None
    preds = torch.load(path, weights_only=False)
    assert np.array_equal(preds["rows"]["test"], rows("test")), f"{path} was made on a different test split"
    return preds["test"]


def test_models(seed: int) -> dict[str, Scored]:
    """The teacher and every trained arm that exists for this seed, scored on the NIH test images."""
    t = teacher_cache()["emb"][rows("test")].float()
    models = {TEACHER: Scored(to_scores(t), t)}
    for arm, label in ARMS.items():
        out = student_out(arm, seed)
        if out is None:
            print(f"  (no runs/{arm}_s{seed}: left out)")
        elif arm == "supervised":
            models[label] = Scored(out.sigmoid().numpy(), None)
        else:
            models[label] = Scored(to_scores(out), out)
    return models


def emit(title: str, df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n### {title}\n")
    print(df.to_markdown(index=False, floatfmt=".3f"))


def macro(y: np.ndarray, s: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, int]:
    """Macro AUROC over the findings that have both classes (in `mask`). Returns (value, findings used)."""
    mask = np.ones(len(y), bool) if mask is None else mask
    ok = [f for f in range(y.shape[1]) if 0 < y[mask, f].sum() < mask.sum()]
    return float(auroc_table(y[mask][:, ok], s[mask][:, ok]).mean()), len(ok)


def fmt_ci(x: SupportsFloat, lo: SupportsFloat, hi: SupportsFloat) -> str:
    return f"{float(x):.3f} [{float(lo):.3f}, {float(hi):.3f}]"


# ---------------------------------------------------------------------------------------------------------------
def check_baseline(seed: int, **_) -> None:
    t_test = unit(teacher_cache()["emb"][rows("test")])
    mu = mean_embedding()
    print(f"mean resultant length of the training teacher embeddings: {mu.norm():.3f} (1 = all identical)")
    shuffled = t_test[torch.from_numpy(np.random.default_rng(0).permutation(len(t_test)))]
    const = unit(mu).expand_as(t_test)
    out = [
        {"embedding": "another test image, at random", **embedding_fidelity(shuffled, t_test, mu)},
        {"embedding": "constant: the mean teacher embedding", **embedding_fidelity(const, t_test, mu)},
    ]
    out[1]["centered cosine"] = float("nan")  # the constant has no deviation from the mean to correlate
    for arm in ("A", "AB", "B"):
        s = student_out(arm, seed)
        if s is not None:
            out.append({"embedding": f"{ARMS[arm]} (seed {seed})", **embedding_fidelity(s, t_test, mu)})
    emit("1. Embedding fidelity vs trivial references (NIH test)", pd.DataFrame(out), f"baseline_s{seed}")


def check_spectrum(seed: int, **_) -> None:
    c = teacher_cache()
    t_test = unit(c["emb"][rows("test")])
    spectra = {"Teacher (test)": spectrum(t_test), "Teacher (train)": spectrum(unit(c["emb"][rows("train")]))}
    for arm in ("A", "AB", "B"):
        s = student_out(arm, seed)
        if s is not None:
            spectra[f"{ARMS[arm]} (test)"] = spectrum(unit(s))
    table = pd.DataFrame(
        [
            {
                "embeddings": name,
                "PCs for 50%": components_for(e, 0.5),
                "PCs for 90%": components_for(e, 0.9),
                "PCs for 95%": components_for(e, 0.95),
                "PCs for 99%": components_for(e, 0.99),
                "participation ratio": participation_ratio(e),
                "top-1 share": e[0] / e.sum(),
            }
            for name, e in spectra.items()
        ]
    )
    emit("2. PCA spectrum of the embeddings (512 dimensions in total)", table, f"spectrum_s{seed}")
    bank = c["bank"][0]  # (14, 2, 512): the training prompt pair
    t_train = unit(c["emb"][rows("train")])
    span = pd.DataFrame(
        [
            {"prompt span": name, "share of teacher variance": variance_in_span(t_train, vectors.reshape(-1, 512))}
            for name, vectors in (
                ("10 seen findings (20 prompt vectors)", bank[SEEN]),
                ("all 14 findings (28 prompt vectors)", bank),
            )
        ]
    )  # fmt: skip
    emit("2b. Teacher variance that lies in the span of the prompt vectors (what B can constrain)", span, "prompt_span")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for name, e in spectra.items():
        ax.plot(np.arange(1, len(e) + 1), np.cumsum(e) / e.sum(), label=name)
    ax.set(xscale="log", xlabel="principal components", ylabel="cumulative variance share", ylim=(0, 1.01))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"spectrum_s{seed}.png", dpi=200)


def reported_teacher_auroc() -> np.ndarray | None:
    """Per-finding teacher test AUROC from the committed results/per_finding_s0.csv, for when the cache is absent."""
    path = RESULTS / "per_finding_s0.csv"
    if not path.exists():
        return None
    col = pd.read_csv(path)[TEACHER]
    return col.str.split(" ").str[0].astype(float).to_numpy()


def check_metadata(seed: int, n_boot: int, **_) -> None:
    m, y_train, y_test = meta(), splits().loc[rows("train"), FINDINGS].to_numpy(), labels_test()
    train, test = rows("train"), rows("test")
    scores: dict[str, np.ndarray] = {}
    for name, followup in (("metadata: age, sex, view", False), ("metadata: age, sex, view, follow-up #", True)):
        x = metadata_features(m, followup)
        s = np.empty((len(test), 14))
        for f in range(14):
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
            s[:, f] = clf.fit(x.iloc[train], y_train[:, f]).predict_proba(x.iloc[test])[:, 1]
        scores[name] = s
    point = {k: auroc_table(y_test, s) for k, s in scores.items()}
    w = weights(n_boot)
    boots = {k: boot_auroc(y_test, s, w) for k, s in scores.items()}
    models: dict[str, Scored] = {}
    try:
        models = test_models(seed)
        point[TEACHER] = auroc_table(y_test, models[TEACHER].scores)
        boots[TEACHER] = boot_auroc(y_test, models[TEACHER].scores, w)
    except Skip as e:
        reported = reported_teacher_auroc()
        print(f"  teacher cache missing ({e}); using the committed per-finding teacher AUROCs, without a paired CI")
        if reported is not None:
            point[TEACHER] = reported
    order = [TEACHER, *scores] if TEACHER in point else list(scores)
    per = pd.DataFrame({"finding": FINDINGS, "held out": [f in HELD_OUT for f in FINDINGS]})
    for k in order:
        per[k] = point[k]
    emit("3. Per-finding NIH test AUROC: metadata only vs teacher", per, "metadata_per_finding")
    summary = []
    for k in order:
        r = {"model": k}
        for g, idx in GROUPS.items():
            if k in boots:
                lo, hi = ci(boots[k][:, idx].mean(1))
                r[g] = fmt_ci(point[k][idx].mean(), lo, hi)
            else:
                r[g] = f"{point[k][idx].mean():.3f}"
        summary.append(r)
    for k in scores:
        if TEACHER in boots:
            r = {"model": f"{k} minus teacher"}
            for g, idx in GROUPS.items():
                lo, hi = ci(boots[k][:, idx].mean(1) - boots[TEACHER][:, idx].mean(1))
                r[g] = fmt_ci(point[k][idx].mean() - point[TEACHER][idx].mean(), lo, hi)
            summary.append(r)
    emit("3b. Macro AUROC (95% patient-bootstrap CI)", pd.DataFrame(summary), "metadata_summary")
    if models:  # does the teacher's signal survive inside one view position?
        view = (m.loc[test, "View Position"] == "AP").to_numpy()
        strat = []
        for k, (s, _) in models.items():
            r = {"model": k, "all test": macro(y_test, s)[0]}
            for name, mask in (("PA only", ~view), ("AP only", view)):
                value, used = macro(y_test, s, mask)
                r[f"{name} ({int(mask.sum())} images, {used} findings)"] = value
            strat.append(r)
        emit("3c. Macro AUROC inside each view position", pd.DataFrame(strat), f"metadata_by_view_s{seed}")


def check_equivalence(seeds: list[int], n_boot: int, margins: list[float], **_) -> None:
    y, w = labels_test(), weights(n_boot)
    t_scores = to_scores(teacher_cache()["emb"][rows("test")])
    t_boot, t_point = boot_auroc(y, t_scores, w), auroc_table(y, t_scores)
    out = []

    def add(seed: int, model: str, group: str, diff_samples: np.ndarray, point: float) -> None:
        lo, hi = ci(diff_samples)
        out.append({
            "seed": seed, "model": model, "group": group, "AUROC diff vs teacher": fmt_ci(point, lo, hi),
            **{f"equivalent within +-{m}": "yes" if equivalent(diff_samples, m) else "no" for m in margins},
        })  # fmt: skip

    for seed in seeds:
        models = {k: v for k, v in test_models(seed).items() if k != TEACHER}
        iu_boot = RESULTS / f"boot_s{seed}.pt"
        iu_meta = RESULTS / f"metrics_s{seed}.json"
        iu, iu_point = None, {}
        if iu_boot.exists() and iu_meta.exists():
            iu = torch.load(iu_boot, weights_only=False)["iu"]
            iu_point = json.loads(iu_meta.read_text())["point_iu"]
        else:
            print(f"  (seed {seed}: no results/boot_s{seed}.pt, so no IU-Xray rows; run scripts/evaluate.py)")
        for name, (s, _) in models.items():
            b, p = boot_auroc(y, s, w), auroc_table(y, s)
            for g, idx in GROUPS.items():
                add(
                    seed,
                    name,
                    f"NIH {g}",
                    b[:, idx].mean(1) - t_boot[:, idx].mean(1),
                    p[idx].mean() - t_point[idx].mean(),
                )
            if iu is not None and name in iu and TEACHER in iu:
                diff = iu[name].mean(1) - iu[TEACHER].mean(1)
                add(seed, name, "IU-Xray", diff, np.mean(iu_point[name]) - np.mean(iu_point[TEACHER]))
    print("\nEquivalence = the 90% bootstrap interval of (student - teacher) lies inside +-margin (TOST, alpha 0.05).")
    print("CIs cover test-patient sampling, not training-seed variation. Supervised is the positive control: a")
    print("student known to differ from the teacher, so 'no' there shows the test can reject.")
    emit("4. Paired AUROC difference student - teacher, with equivalence margins", pd.DataFrame(out), "equivalence")


def agree(a: Scored, b: Scored, queries: np.ndarray) -> dict[str, float]:
    """How closely model a follows model b (the reference), on the NIH test images."""
    rho = spearman_cols(a.scores, b.scores)
    r = {f"Spearman {g}": rho[idx].mean() for g, idx in GROUPS.items()}
    r[f"top-{TOP_FRAC:.0%} overlap"] = topk_overlap(b.scores, a.scores, TOP_FRAC).mean()
    if a.emb is not None and b.emb is not None:
        r[f"kNN@{KNN_K} overlap"] = knn_overlap(a.emb.to(DEVICE), b.emb.to(DEVICE), queries, KNN_K).mean()
    else:
        r[f"kNN@{KNN_K} overlap"] = float("nan")
    return r


@cache
def knn_queries() -> np.ndarray:
    n = len(rows("test"))
    return np.sort(np.random.default_rng(0).choice(n, min(KNN_QUERIES, n), replace=False))


def check_agreement(seed: int, **_) -> None:
    models = test_models(seed)
    ref = models[TEACHER]
    n = len(rows("test"))
    table = [{"model": k, **agree(v, ref, knn_queries())} for k, v in models.items() if k != TEACHER]
    table.append({"model": "chance", "Spearman all 14": 0.0, "Spearman seen (10)": 0.0, "Spearman held-out (4)": 0.0,
                  f"top-{TOP_FRAC:.0%} overlap": TOP_FRAC, f"kNN@{KNN_K} overlap": KNN_K / (n - 1)})  # fmt: skip
    emit(f"5. Agreement with the teacher (seed {seed}, NIH test)", pd.DataFrame(table), f"agreement_s{seed}")


def embed_rows(model, idx: np.ndarray, batch: int = 256) -> torch.Tensor:
    store = open_images()
    out = [
        encode_images(model, torch.from_numpy(store[idx[i : i + batch]]).to(DEVICE)).cpu()
        for i in range(0, len(idx), batch)
    ]
    return torch.cat(out)


def checkpoint_scored(path) -> Scored:
    """Zero-shot scores and embeddings of another released CheXzero checkpoint on the NIH test images."""
    cache_f = DATA / "cache" / f"ckpt_test_{path.stem}.pt"
    test = rows("test")
    if cache_f.exists():
        d = torch.load(cache_f, weights_only=True)
        if len(d["emb"]) == len(test):
            return Scored(d["scores"].numpy(), d["emb"].float())
    need(DATA / "nih_224.npy", "scripts/prepare_nih.py")
    print(f"  embedding {len(test)} test images with {path.name}", flush=True)
    model = load_teacher(path)
    emb = embed_rows(model, test)
    scores = prompt_probs(emb.to(DEVICE), text_bank(model)).cpu()[:, 0]
    cache_f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"emb": emb.half(), "scores": scores}, cache_f)
    del model
    empty_cache()
    return Scored(scores.numpy(), emb)


def check_checkpoints(seed: int, **_) -> None:
    paths = sorted(p for p in CKPT_DIR.glob("*.pt") if p != CKPT) if CKPT_DIR.exists() else []
    if not paths:
        raise Skip(f"no other checkpoints in {CKPT_DIR.relative_to(ROOT)} (scripts/download.sh)")
    models = test_models(seed)
    ref, y = models[TEACHER], labels_test()
    others = {p.stem: checkpoint_scored(p) for p in paths}
    q = knn_queries()
    # (a) every model against the pinned teacher: do other teachers agree with it as closely as the students do?
    a = [{"model": f"{TEACHER} (pinned)", "macro AUROC": macro(y, ref.scores)[0]}]
    a += [
        {"model": f"checkpoint {k}", "macro AUROC": macro(y, v.scores)[0], **agree(v, ref, q)}
        for k, v in others.items()
    ]
    a += [
        {"model": k, "macro AUROC": macro(y, v.scores)[0], **agree(v, ref, q)}
        for k, v in models.items()
        if k != TEACHER
    ]
    emit(
        "6a. Agreement with the pinned teacher: other CheXzero checkpoints vs the students",
        pd.DataFrame(a),
        f"checkpoints_vs_pinned_s{seed}",
    )
    # (b) every model against the other checkpoints: does a student inherit the pinned teacher's own quirks?
    pool = {**models, **{f"checkpoint {k}": v for k, v in others.items()}}
    b = []
    for name, v in pool.items():
        refs = [o for k, o in others.items() if f"checkpoint {k}" != name]
        mean = pd.DataFrame([agree(v, o, q) for o in refs]).mean()
        b.append({"model": name, "n references": len(refs), **mean.to_dict()})
    emit(
        "6b. Agreement with the other checkpoints (each model against the checkpoints other than itself)",
        pd.DataFrame(b),
        f"checkpoints_vs_others_s{seed}",
    )


def check_disagreement(seed: int, arm: str, tail: float, **_) -> None:
    c, test, m = teacher_cache(), rows("test"), meta()
    out = student_out(arm, seed)
    if out is None or arm == "supervised":
        raise Skip(f"runs/{arm}_s{seed}/preds.pt has no embedding to compare")
    need(DATA / "nih_224.npy", "scripts/prepare_nih.py")
    t, s = unit(c["emb"][test]), unit(out)
    cos = (t * s).sum(-1).numpy()
    q = np.quantile(cos, [0, 0.001, 0.01, tail, 0.1, 0.5])
    print(
        f"cosine to teacher, arm {arm}: min {q[0]:.3f}, 0.1% {q[1]:.3f}, 1% {q[2]:.3f}, "
        f"{tail:.0%} {q[3]:.3f}, 10% {q[4]:.3f}, median {q[5]:.3f}"
    )
    in_tail = cos <= q[3]
    mt, y = m.iloc[test], labels_test()
    store = open_images()
    stats = []
    for i in range(0, len(test), 2048):
        x = store[test[i : i + 2048]].astype(np.float32)
        stats.append(np.stack([x.mean((1, 2)), x.std((1, 2)), (x == 0).mean((1, 2))], 1))
    stats = np.concatenate(stats)
    table = pd.DataFrame({
        "age": mt["Patient Age"].clip(upper=100).to_numpy(), "female": (mt["Patient Gender"] == "F").to_numpy(),
        "AP view": (mt["View Position"] == "AP").to_numpy(), "follow-up #": mt["Follow-up #"].to_numpy(),
        "no finding": y.sum(1) == 0, "number of findings": y.sum(1),
        **{f: y[:, i] for i, f in enumerate(FINDINGS)},
        "image mean intensity": stats[:, 0], "image std": stats[:, 1], "share of zero pixels": stats[:, 2],
        "teacher typicality (cos to mean)": (t @ unit(mean_embedding())).numpy(),
    })  # fmt: skip
    patients = mt["patient"].to_numpy()
    print(f"{int(in_tail.sum())} images in the tail, from {len(set(patients[in_tail]))} patients")
    emit(
        f"17. Lowest {tail:.0%} of cosine to teacher (arm {arm}, seed {seed}) vs the rest",
        compare_groups(table, in_tail),
        f"disagreement_{arm}_s{seed}",
    )
    worst = np.argsort(cos)[:24]
    pd.DataFrame({
        "image": mt["image"].to_numpy()[worst], "patient": patients[worst], "cosine": cos[worst],
        "labels": mt["Finding Labels"].to_numpy()[worst], "view": mt["View Position"].to_numpy()[worst],
        "age": mt["Patient Age"].to_numpy()[worst],
    }).to_csv(OUT / f"disagreement_worst_{arm}_s{seed}.csv", index=False)  # fmt: skip
    fig, axes = plt.subplots(4, 6, figsize=(12, 8.6))
    for ax, j in zip(axes.flat, worst, strict=True):
        ax.imshow(store[test[j]], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"cos {cos[j]:.2f}\n{mt['Finding Labels'].iloc[j][:28]}", fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / f"disagreement_worst_{arm}_s{seed}.png", dpi=150)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(cos, bins=100)
    ax.axvline(q[3], color="r", lw=1, label=f"{tail:.0%} tail")
    ax.set(yscale="log", xlabel=f"cosine to teacher ({ARMS[arm]})", ylabel="test images")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"disagreement_hist_{arm}_s{seed}.png", dpi=200)


CHECKS = {
    "baseline": check_baseline,
    "spectrum": check_spectrum,
    "metadata": check_metadata,
    "equivalence": check_equivalence,
    "agreement": check_agreement,
    "checkpoints": check_checkpoints,
    "disagreement": check_disagreement,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checks", nargs="+", choices=list(CHECKS), default=list(CHECKS))
    p.add_argument("--seed", type=int, default=0, help="training seed used by every check except equivalence")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="training seeds for equivalence")
    p.add_argument("--arm", default="A", choices=["A", "B", "AB"], help="arm analysed by disagreement")
    p.add_argument("--tail", type=float, default=0.02, help="disagreement: share of images with the lowest cosine")
    p.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples (1000 matches scripts/evaluate.py)")
    p.add_argument("--margins", type=float, nargs="+", default=[0.005, 0.01, 0.02], help="equivalence margins in AUROC")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.checks:
        print(f"\n===== {name} =====", flush=True)
        try:
            CHECKS[name](seed=a.seed, seeds=a.seeds, arm=a.arm, tail=a.tail, n_boot=a.n_boot, margins=a.margins)
        except Skip as e:
            print(f"skip {name}: {e}")


if __name__ == "__main__":
    main()
