"""Mean +- std over seeds of the headline macro AUROCs, from results/metrics<tag>_s<seed>.json
(run scripts/evaluate.py for each seed first). Writes results/seeds<tag>.csv.

Usage: uv run python scripts/seeds.py [--tag _e30]
"""

import argparse
import json

import numpy as np
import pandas as pd

from medical_vlm_distillation.data import FINDINGS, ROOT

RES = ROOT / "results"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="")
    tag = p.parse_args().tag
    runs = [json.loads(f.read_text()) for f in sorted(RES.glob(f"metrics{tag}_s*.json"))]
    held = [FINDINGS.index(f) for f in runs[0]["held_out"]]
    seen = [i for i in range(14) if i not in held]
    cols = {"all 14": list(range(14)), "seen": seen, "held-out": held}
    rows = []
    for m in runs[0]["point"]:
        have = [r for r in runs if m in r["point"]]  # e.g. the best-val-epoch row exists only for retrained runs
        vals = {k: [np.mean(np.array(r["point"][m])[idx]) for r in have] for k, idx in cols.items()}
        vals["IU-Xray"] = [np.mean(r["point_iu"][m]) for r in have]
        ret = [r["retrieval_iu"][m]["R@10"] for r in have if m in r.get("retrieval_iu", {})]
        vals["IU R@10"] = ret if len(ret) == len(have) else []
        row = {k: f"{np.mean(v):.3f} +- {np.std(v):.3f}" if v else "n/a" for k, v in vals.items()}
        rows.append({"model": m, **row, "seeds": len(have)})
    t = pd.DataFrame(rows)
    t.to_csv(RES / f"seeds{tag}.csv", index=False)
    print(f"{len(runs)} seeds\n")
    print(t.to_markdown(index=False))


if __name__ == "__main__":
    main()
