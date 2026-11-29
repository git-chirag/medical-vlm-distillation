# Results

Every number below comes with the command that produced it. AUROC CIs are 95% patient-level bootstrap intervals (1000 resamples, same resamples for every model, so the comparisons are paired).

## 1. Data and split audit

`uv run python scripts/prepare_nih.py` then the audit in `load_splits` + `assert_patient_disjoint`:

| split | images | patients |
|---|---:|---:|
| train | 78,025 | 25,207 |
| val | 8,499 | 2,801 |
| test (official NIH test list) | 25,596 | 2,797 |

- Patient overlap between the splits is zero (asserted).
- train + val = 86,524 = the official train_val list. All 112,120 images were decoded, and none is blank.
- Positive rate is higher in test than in train or val for every finding. For example, Pneumothorax is 10.4% in test vs 3.1% in train. This is a known property of the official split: test patients have more follow-up scans.

## 2. Preprocessing check

`uv run python scripts/check_preprocessing.py` compares CheXzero's own float pipeline with our stored uint8 224 images on 256 images. The teacher-embedding cosine is min 0.999864, mean 0.999972.

## 3. Teacher zero-shot (CheXzero, `best_64_5e-05_original_22000_0.864.pt`)

`uv run python scripts/cache_teacher.py`, NIH **val**, training prompt pair `"{}"` / `"no {}"`:

**Macro AUROC 0.701.** CARZero reports about 0.71 for CheXzero on ChestX-ray14, so the reproduction holds.

| finding | val AUROC | | finding | val AUROC |
|---|---:|---|---|---:|
| Atelectasis | 0.764 | | Consolidation | 0.797 |
| Cardiomegaly | 0.797 | | Edema | 0.908 |
| Effusion | 0.860 | | Emphysema | 0.740 |
| Infiltration | 0.612 | | Fibrosis | 0.525 |
| Mass | 0.698 | | Pleural_Thickening | 0.658 |
| Nodule | 0.535 | | Hernia | 0.464 |
| Pneumonia | 0.705 | | | |
| Pneumothorax | 0.750 | | | |

Val macro AUROC for the other prompt pairs: 0.705, 0.699, 0.664, 0.704 and 0.707.

**Held-out findings** (fixed in commit a657f10, before any student run): Cardiomegaly, Pneumothorax, Emphysema, Mass.

- The rule was teacher val AUROC >= 0.65 and four different kinds of finding: heart size, pleural air, diffuse lung damage, and a focal lesion.
- Three of the four are also scored on IU-Xray.

## 4. Overfit checks (256 training images, 30 epochs)

`uv run python -m medical_vlm_distillation.train {arm} --epochs 30 --limit 256 --name overfit_{arm}`

| arm | train loss, epoch 0 -> 29 | fit on those 256 images |
|---|---|---|
| supervised | 0.744 -> 0.039 | macro AUROC 1.000 |
| A | 0.926 -> 0.056 | cosine to teacher 0.937 |
| B | 0.439 -> 0.001 | score correlation with teacher 0.842 (all 14 findings) |

One full epoch takes 58 s: 609 steps at batch 128, bf16, RTX 3080 Laptop. One epoch of A already gives val cosine 0.975 to the teacher and val macro AUROC 0.690.

## 5. Epoch budget

Every arm trains for **5 epochs** (OneCycle, last epoch kept). The first plan was 30 epochs, but the 30-epoch supervised run memorized the training set:

- Train loss fell from 0.25 to 0.0000.
- Val macro AUROC peaked at 0.799 in epoch 2, then fell to 0.704 by epoch 30.

The 5-epoch supervised run still peaks early (0.809 in epoch 3, 0.779 at the end). The last epoch is kept for every arm, so the supervised baseline is somewhat understated. Section 12 adds the supervised model at its best val epoch.

5 epochs was chosen from that val curve alone, before any distillation run, and it applies to every arm. The 30-epoch runs are kept as an ablation (`runs/<arm>_e30_s0`, `EPOCHS=30 SEEDS=0 scripts/run_all.sh`).

5-epoch val curves (`runs/<arm>_s0/train.log`):

| arm | val per epoch |
|---|---|
| supervised | macro AUROC 0.771, 0.799, 0.809, 0.796, 0.779 |
| A | cosine to teacher 0.976 -> 0.984; macro AUROC 0.693 -> 0.696 |
| B | score corr 0.868 -> 0.881; cosine to teacher 0.19, as expected, since only the prompt directions are trained |
| A+B | cosine to teacher 0.969 -> 0.981; macro AUROC 0.689 -> 0.696 |

## 6. Main results, seed 0

`scripts/run_all.sh` then `uv run python scripts/evaluate.py --seed 0` writes `results/main_s0.csv`. Values are NIH official test unless marked; 95% patient-bootstrap CIs.

| model | macro AUROC (all 14) | seen (10) | held-out (4) | retention vs teacher | IU-Xray macro (12) |
|---|---|---|---|---|---|
| Teacher (CheXzero) | 0.653 [0.643, 0.662] | 0.643 [0.631, 0.654] | 0.679 [0.665, 0.694] | 1.000 | 0.831 [0.814, 0.846] |
| Supervised | 0.760 [0.750, 0.767] | 0.738 [0.726, 0.747] | 0.814 [0.802, 0.824] | 1.163 [1.145, 1.181] | 0.759 [0.740, 0.779] |
| Supervised (best val epoch) | 0.788 [0.780, 0.795] | 0.768 [0.758, 0.776] | 0.840 [0.829, 0.850] | 1.207 [1.190, 1.224] | 0.821 [0.803, 0.839] |
| A: embedding | 0.653 [0.643, 0.661] | 0.642 [0.631, 0.653] | 0.679 [0.664, 0.693] | 0.999 [0.996, 1.002] | 0.833 [0.816, 0.849] |
| B: score | 0.620 [0.609, 0.630] | 0.642 [0.630, 0.653] | 0.563 [0.546, 0.579] | 0.948 [0.942, 0.956] | 0.796 [0.778, 0.813] |
| A+B | 0.652 [0.642, 0.661] | 0.643 [0.631, 0.655] | 0.675 [0.659, 0.689] | 0.998 [0.995, 1.001] | 0.828 [0.812, 0.845] |

What it shows:

- **A keeps essentially all of the teacher**, on seen findings, held-out findings and the external set alike, with 7.7x fewer image-encoder parameters and about 2x to 4x lower latency, depending on device and batch size (section 9). A's loss never uses the findings or prompts, so no finding is seen or held out for A; the split only matters for B and A+B.
- **B matches the teacher only where it was trained.** On held-out findings it drops from 0.679 to 0.563. Emphysema goes to 0.480, below chance. On IU-Xray, held-out Cardiomegaly falls from 0.935 to 0.838 and Emphysema from 0.885 to 0.657, while seen findings stay at the teacher's level.
- **A+B is the same as A within the CIs.** Adding B neither helps nor hurts.
- **Supervised beats the teacher on NIH. On IU-Xray it is behind, but mostly because it overfits.** At its last epoch it scores 0.759 on IU-Xray, against 0.831 for the teacher and 0.833 for A. Stopped at its best NIH val epoch (the third of five), it scores 0.821, inside the teacher's CI (section 12). It learns NIH's own labels, including Hernia, Fibrosis and Nodule, where the teacher is near chance. Its "held-out" column is not held out, since it trains on all 14 labels.
- **The teacher is lower on the official test list (0.653) than on val (0.701).** The same preprocessing feeds both splits, and the val number matches the published one. The biggest drops are Emphysema (0.740 -> 0.579) and Mass (0.698 -> 0.570), both held out, so the held-out set is harder on test than its val AUROC suggested.
- IU-Xray uses 12 findings. Mass (17 positives) and Fibrosis (18) fall under the 20-positive minimum.

Per-finding tables: `results/per_finding_s0.csv` and `results/per_finding_iu_s0.csv`. Figures: `uv run python scripts/figures.py --seed 0` writes `results/figures/macro_auroc_s0.png`, `per_finding_s0.png` and `paraphrases_s0.png`.

Agreement with the teacher on NIH test (`results/agreement_s0.csv`):

| model | cosine to teacher embedding | score corr, seen | score corr, held-out |
|---|---:|---:|---:|
| A | 0.981 | 0.966 | 0.961 |
| B | 0.186 | 0.963 | 0.678 |
| A+B | 0.976 | 0.966 | 0.953 |

## 6b. Across seeds 0-2

Run `uv run python scripts/evaluate.py --seed {0,1,2}`, then `uv run python scripts/seeds.py`, which writes `results/seeds.csv`. Values are mean +- std of the point macro AUROC over 3 training seeds. The teacher is fixed, so its std is 0.

| model | NIH all 14 | seen (10) | held-out (4) | IU-Xray (12) |
|---|---|---|---|---|
| Teacher (CheXzero) | 0.653 | 0.643 | 0.679 | 0.831 |
| Supervised | 0.760 +- 0.002 | 0.737 +- 0.002 | 0.818 +- 0.004 | 0.765 +- 0.004 |
| Supervised (best val epoch) | 0.790 +- 0.003 | 0.767 +- 0.002 | 0.849 +- 0.007 | 0.815 +- 0.010 |
| A: embedding | 0.652 +- 0.001 | 0.641 +- 0.001 | 0.679 +- 0.001 | 0.831 +- 0.002 |
| B: score | 0.617 +- 0.002 | 0.642 +- 0.001 | 0.557 +- 0.009 | 0.796 +- 0.001 |
| A+B | 0.652 +- 0.000 | 0.642 +- 0.001 | 0.675 +- 0.001 | 0.828 +- 0.000 |

Seed std is at most 0.009, far below the gaps between the teacher, supervised and B. The largest seed effect is B on held-out findings: 0.563, 0.564 and 0.544. Single findings move more (B on Pneumothorax: 0.637, 0.571, 0.548). A and A+B differ by at most 0.004, too little to rank them.

## 7. Prompt paraphrases (NIH test, macro AUROC over 14, seed 0)

`results/paraphrase_s0.csv`. The training pair is `"{}"` / `"no {}"`, and the other 5 pairs were never used in training.

| model | train pair | withheld mean | spread (max-min) | mean per-finding std |
|---|---:|---:|---:|---:|
| Teacher | 0.653 | 0.644 | 0.042 | 0.024 |
| A | 0.653 | 0.643 | 0.043 | 0.023 |
| B | 0.620 | 0.616 | 0.016 | 0.017 |
| A+B | 0.652 | 0.641 | 0.042 | 0.024 |

A and A+B carry the teacher's prompt sensitivity over unchanged, including its weak pair, `"{} is present"` / `"{} is absent"`. B has a smaller spread, but that is not robustness. Its held-out findings sit near chance under every prompt, which flattens the spread.

## 8. Qualitative

`uv run python scripts/qualitative.py --arm B --seed 0` (and `--arm A`) writes `results/figures/tsne_s0.png` and `gradcam_{A,B}_s0.png`.

- **t-SNE** of 3,000 test embeddings: A and A+B keep the teacher's cluster layout. B's layout is different, because it only constrains 10 prompt directions.
- **Grad-CAM**, using the same prompt-score target for both models, on the test positives where teacher and student rank most differently:
  - For B, these are held-out Pneumothorax cases. The teacher ranks them at the 98-100th percentile and B at the 12-14th. B's maps sit on the shoulders and neck, the teacher's on the lung fields.
  - For A, the largest disagreements are on Infiltration.

## 9. Efficiency

`uv run python scripts/efficiency.py` writes `results/efficiency.csv`. Image encoder only, fp32, RTX 3080 Laptop, 8 CPU threads. Each latency is the median of 7 timed blocks. One run:

| model | params (M) | fp32 size (MB) | GPU ms/img, batch 1 | GPU ms/img, batch 64 | CPU ms/img, batch 1 |
|---|---:|---:|---:|---:|---:|
| Teacher image encoder (ViT-B/32) | 87.8 | 335 | 3.28 | 1.23 | 43.4 |
| Student (MobileNetV3-Small + 512-d proj) | 1.2 | 5 | 2.98 | 0.17 | 4.0 |
| Student (MobileNetV3-Large + 512-d proj) | 3.5 | 13 | 3.74 | 0.47 | 7.9 |
| Student (ResNet-18 + 512-d proj) | 11.4 | 44 | 1.46 | 0.39 | 11.7 |
| Student (ResNet-34 + 512-d proj) | 21.5 | 82 | 2.61 | 0.71 | 18.2 |

Latency on this laptop moves between runs by more than the medians remove, because clocks and power state change. Over 6 runs, the ResNet-18 student was 2.2x to 2.6x faster than the teacher on GPU at batch 1 (one outlier at 4.0x), 2.2x to 4.0x faster at batch 64 and 3.0x to 4.5x faster on CPU. Quote those ranges, not one run. Parameter counts and sizes are exact: the ResNet-18 student has 7.7x fewer parameters.

The MobileNets are the fastest on CPU and at batch 64, but at GPU batch 1 they are no faster than ResNet-18, since their many small layers leave the GPU idle. Text embeddings are cached, so at inference there is no text encoder.

## 10. Ablation: 30 epochs instead of 5 (seed 0)

`EPOCHS=30 SEEDS=0 scripts/run_all.sh`, then `uv run python scripts/evaluate.py --seed 0 --tag _e30`. Outputs are `results/*_e30_s0.*`.

| model | NIH all 14 | seen (10) | held-out (4) | IU-Xray (12) |
|---|---|---|---|---|
| Teacher (CheXzero) | 0.653 [0.643, 0.662] | 0.643 [0.631, 0.654] | 0.679 [0.665, 0.694] | 0.831 [0.814, 0.846] |
| Supervised | 0.700 [0.691, 0.709] | 0.672 [0.660, 0.683] | 0.770 [0.758, 0.780] | 0.681 [0.655, 0.705] |
| A: embedding | 0.652 [0.642, 0.661] | 0.642 [0.630, 0.653] | 0.676 [0.661, 0.690] | 0.832 [0.816, 0.849] |
| B: score | 0.619 [0.609, 0.629] | 0.642 [0.630, 0.653] | 0.563 [0.546, 0.579] | 0.800 [0.783, 0.817] |
| A+B | 0.653 [0.642, 0.661] | 0.642 [0.630, 0.653] | 0.679 [0.665, 0.693] | 0.832 [0.816, 0.848] |

- 6x the training does not change any distilled arm. Every number is within 0.004 of the 5-epoch run.
- Supervised loses 0.06 on NIH test (0.760 -> 0.700) and 0.08 on IU-Xray (0.759 -> 0.681). The distilled arms do not overfit at this length and the supervised arm does.
- B's held-out gap is the same at 30 epochs (0.563). Training longer does not close it.
- Cosine to the teacher embedding: A 0.983, B 0.200, A+B 0.982. Score corr held-out: A 0.963, B 0.699, A+B 0.961.

## 11. IU-Xray image-to-report retrieval (seed 0)

`uv run python scripts/evaluate.py --seed 0` writes `results/retrieval_s0.csv`. Every other test asks about the same 14 finding names. This one asks whether the student keeps the teacher's free-text space. Each frontal IU-Xray image is scored against every distinct report text, and we check where its own report ranks.

- Report text is the impression followed by the findings, with the `XXXX` de-identification tokens removed. The teacher's text encoder truncates at 77 tokens. 23% of reports are longer, so the impression is kept and the end of the findings is cut.
- Identical report texts count as one candidate. Many IU reports are templated normals, so without this step the right answer would often have dozens of exact copies. That leaves 3,703 images with a report and 2,901 distinct candidates.
- Students are scored against the teacher's report embeddings, the same way they are scored against its prompts. CIs are 95% patient-level bootstrap intervals.
- The supervised model has a 14-logit head and no text space, so it cannot be scored.

| model | R@1 | R@5 | R@10 | median rank |
|---|---|---|---|---:|
| Teacher (CheXzero) | 0.008 [0.005, 0.011] | 0.028 [0.023, 0.034] | 0.043 [0.036, 0.050] | 556 |
| A: embedding | 0.008 [0.005, 0.011] | 0.029 [0.023, 0.034] | 0.044 [0.037, 0.051] | 543 |
| B: score | 0.001 [0.000, 0.002] | 0.004 [0.002, 0.007] | 0.008 [0.005, 0.011] | 1120 |
| A+B | 0.007 [0.004, 0.009] | 0.027 [0.022, 0.033] | 0.046 [0.040, 0.054] | 543 |
| Chance | 0.000 | 0.002 | 0.003 | 1451 |

- **A and A+B keep the teacher's retrieval**: every recall is within the teacher's CI. So embedding matching carries over more than the 14 findings. It also carries over how images line up with free-text reports.
- **B loses it.** Its R@10 falls from 0.043 to 0.008, about 2x chance, and its median rank roughly doubles. Matching 10 prompt directions does not reconstruct the rest of the embedding. This matches its 0.19 cosine to the teacher (section 6).
- The absolute numbers are low for every model, the teacher included: R@10 is about 14x chance. CheXzero was trained on MIMIC-CXR impressions, and finding one specific report among 2,901 is much harder than a present/absent prompt pair. The comparison that matters is student vs teacher.
- Over seeds 0-2 (`results/seeds.csv`), R@10 is 0.045 +- 0.001 for A, 0.008 +- 0.001 for B and 0.046 +- 0.001 for A+B.

## 12. Supervised at its best val epoch

`uv run python -m medical_vlm_distillation.train supervised ...` now also saves `best.pt`, the epoch with the highest NIH **val** macro AUROC. `scripts/evaluate.py` reports it as the row `Supervised (best val epoch)`, next to the last-epoch row. It uses the same run and the same labels, so it costs no extra training. Only the supervised arm is selected this way, because it is the only arm trained on labels. The distilled arms still keep their last epoch.

This asks whether "supervised is better on NIH but transfers worse to IU-Xray" (section 6) is just a product of judging the supervised model after it starts to overfit.

Supervised runs made before `best.pt` existed must be retrained. `scripts/run_all.sh` does this automatically: it retrains any supervised run without `best.pt` and skips the other finished runs. Then rerun `scripts/evaluate.py` for each seed and `scripts/seeds.py`.

Results, mean +- std over seeds 0-2 (`results/seeds.csv`; seed 0 with CIs in section 6):

| model | NIH all 14 | seen (10) | held-out (4) | IU-Xray (12) |
|---|---|---|---|---|
| Teacher (CheXzero) | 0.653 | 0.643 | 0.679 | 0.831 |
| Supervised (last epoch) | 0.760 +- 0.002 | 0.737 +- 0.002 | 0.818 +- 0.004 | 0.765 +- 0.004 |
| Supervised (best val epoch) | 0.790 +- 0.003 | 0.767 +- 0.002 | 0.849 +- 0.007 | 0.815 +- 0.010 |
| A: embedding | 0.652 +- 0.001 | 0.641 +- 0.001 | 0.679 +- 0.001 | 0.831 +- 0.002 |

- The best val epoch is the third of five (epoch 2, counting from 0; section 5 counts from 1) for all three seeds, with val macro AUROC 0.809, 0.812 and 0.811. The last-epoch model is overfit.
- Stopping early adds 0.03 on NIH and 0.05 on IU-Xray. Most of the IU-Xray gap in section 6 was overfitting: early-stopped supervised is 0.016 below the teacher on average, and on seed 0 (0.821 [0.803, 0.839]) its CI contains the teacher's 0.831.
- So "supervised transfers worse" holds only weakly. What the distilled students keep that supervised cannot have is the text space: prompts for any finding, and report retrieval (section 11). They also use no labels.
- The retrained last-epoch runs reproduce the old ones exactly (seed 0: 0.760 NIH, 0.759 IU-Xray).

## 13. Compression curves: student size and number of unlabeled images (arm A, seed 0)

`scripts/run_sweep.sh`, then `uv run python scripts/sweep.py --seed 0`. Outputs are `results/sweep_s0.csv` and `results/figures/sweep_s0.png`, plus the usual per-run tables `results/*_<tag>_s0.*`.

The main result has only one compression point: ResNet-18 trained on all 78k images keeps essentially all of the teacher. The two sweeps look for where that stops being true. Both use arm A, the arm that matches the teacher, with the same loss, optimizer, schedule and evaluation as the main runs. In each sweep only one thing changes.

**Student size.** Every student is an ImageNet backbone plus one fresh linear layer to 512-d. For MobileNetV3, its whole classifier block is replaced. Each trains for 5 epochs on all training images.

| student | params (M) | compression vs teacher (87.8M) | run |
|---|---:|---:|---|
| MobileNetV3-Small | 1.2 | 72x | `runs/A_mobilenet_v3_small_s0` |
| MobileNetV3-Large | 3.5 | 25x | `runs/A_mobilenet_v3_large_s0` |
| ResNet-18 (main) | 11.4 | 7.7x | `runs/A_s0` |
| ResNet-34 | 21.6 | 4.1x | `runs/A_resnet34_s0` |

ResNet-50 is left out, because batch 128 risks running out of memory on an 8 GB GPU. Latency for every student is in `scripts/efficiency.py`.

**Number of unlabeled images.** ResNet-18 trains on 1k, 5k or 20k training images (`runs/A_n<N>_s0`), against 78,025 for the main run.
- The subsets are nested: one fixed shuffle (seed 682), cut at each size.
- Every subset trains for the same 3,045 optimizer steps as the full 5-epoch run, which means more epochs over fewer images. Without this, a smaller set would also mean less training.
- The val monitor runs about 10 times per run (`--monitor-every`). It is for the log only and never picks a checkpoint.
- No labels are used at any size, so this measures how many unlabeled X-rays distillation needs.

Each point reports NIH macro AUROC (all 14 and held-out), IU-Xray macro AUROC, IU-Xray report retrieval R@10 and cosine to the teacher, with 95% patient-bootstrap CIs where available. The teacher is drawn as a reference line.

Results (`results/sweep_s0.csv`, `results/figures/sweep_s0.png`), 95% patient-bootstrap CIs. Retention is the student's macro AUROC divided by the teacher's.

| sweep | student | NIH all 14 | NIH held-out (4) | IU-Xray (12) | retention (NIH / held-out / IU) | IU R@10 | cosine to teacher |
|---|---|---|---|---|---|---:|---:|
| size | MobileNetV3-Small, 1.2M | 0.644 [0.635, 0.653] | 0.670 [0.655, 0.686] | 0.823 [0.806, 0.840] | 0.986 / 0.987 / 0.990 | 0.036 | 0.974 |
| size | MobileNetV3-Large, 3.5M | 0.651 [0.641, 0.659] | 0.677 [0.662, 0.692] | 0.825 [0.808, 0.842] | 0.996 / 0.997 / 0.994 | 0.043 | 0.980 |
| size | ResNet-18, 11.4M (main) | 0.653 [0.643, 0.661] | 0.679 [0.664, 0.693] | 0.833 [0.816, 0.849] | 0.999 / 0.999 / 1.003 | 0.044 | 0.981 |
| size | ResNet-34, 21.5M | 0.653 [0.643, 0.661] | 0.680 [0.665, 0.695] | 0.834 [0.816, 0.850] | 0.999 / 1.002 / 1.004 | 0.048 | 0.982 |
| data | 1k images | 0.622 [0.612, 0.631] | 0.623 [0.607, 0.638] | 0.801 [0.783, 0.818] | 0.952 / 0.918 / 0.964 | 0.025 | 0.943 |
| data | 5k images | 0.644 [0.634, 0.652] | 0.667 [0.652, 0.682] | 0.817 [0.800, 0.833] | 0.985 / 0.982 / 0.983 | 0.036 | 0.970 |
| data | 20k images | 0.651 [0.641, 0.660] | 0.677 [0.663, 0.692] | 0.831 [0.814, 0.847] | 0.997 / 0.998 / 1.000 | 0.046 | 0.978 |
| data | 78k images (main) | 0.653 [0.643, 0.661] | 0.679 [0.664, 0.693] | 0.833 [0.816, 0.849] | 0.999 / 0.999 / 1.003 | 0.044 | 0.981 |

Teacher: 0.653 NIH, 0.679 held-out, 0.831 IU-Xray, R@10 0.043.

- **Student size hardly matters.** MobileNetV3-Small, 72x fewer parameters than the teacher, keeps about 99% of its macro AUROC on all three tests. Only retrieval drops at the smallest size (R@10 0.036 vs 0.043). ResNet-34 adds nothing over ResNet-18.
- **The number of unlabeled images matters more.** 20k images match the full 78k. 5k keep about 98%. At 1k the student falls outside the teacher's CI: 0.622 on NIH and 0.623 on held-out findings (92% retention), and R@10 drops to 0.025.
- **Held-out findings go first.** At 1k images, held-out retention (0.918) falls further than all-14 (0.952), so the rarer abilities need more data to carry over.
- Seed 0 only. The CIs cover test patients, not training seeds; section 6b suggests seed std of about 0.001-0.002 for A, so gaps under about 0.01 between sweep points are not meaningful.
- Steps: 3,045 for the size sweep. The data subsets round their epoch count up, so they train 3,045 (1k: 435 epochs), 3,081 (5k) and 3,120 (20k) steps, at most 2.5% more than the full run.

