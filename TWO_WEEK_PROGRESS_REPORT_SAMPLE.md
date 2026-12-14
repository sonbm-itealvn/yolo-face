# Two-Week Research Progress Report
**Topic:** Low-light (10 lux) face detection on Ambarella CV75 (Public Datasets Phase)  
**Reporting period:** 2026-11-16 – 2026-11-30 *(SAMPLE)*     **Author:** [Your Name]

> **⚠️ SAMPLE / PLACEHOLDER NOTICE:** Metrics marked `(SAMPLE)` are illustrative placeholder values for checking layout. Replace them with your actual evaluation outputs before submitting. Currently, this report assumes **only public online datasets** are available (no internal CV75 camera dataset or internal benchmark dataset).

---

## 1. Summary
* **Scope this period:** Improving low-light performance using **publicly available datasets only**. Other KPIs (CV75 speed, demo) are not the focus of this report.
* **Approach:** Continue training the lightened `yolov8n-face` (`width = 0.13`) on a mixed public dataset: 50% well-lit (`WIDER FACE` + `COCO-Face`), 30% synthetic low-light (`WIDER FACE`), and 20% real low-light (`DARK FACE`).
* **Status *(SAMPLE)*:** Public datasets (`WIDER FACE`, `COCO-Face`, `DARK FACE`) prepared in 15-column YOLO-Face format; synthetic 10 lux degradation pipeline and 50/30/20 batch sampler implemented and verified on 100 batches; baseline evaluation completed on `COCO-Face 5%` and `DARK FACE val` (first mixed training run ready to start).
* **Request:** Confirm the target AP threshold on public low-light validation (`DARK FACE val`) relative to `COCO-Face 5%`, and confirm whether any target-sensor dataset will be provided in a future phase.

---

## 2. Background
The baseline model is `yolov8n-face`, lightened to `width = 0.13`. It currently meets the `COCO-Face 5%` AP target (**94.1%** *(SAMPLE)*) and the CV75 speed target (**54.2 FPS** *(SAMPLE)*). Its weakness is low light: on public low-light validation (`DARK FACE val`) it reaches **71.5%** *(SAMPLE)*, compared with **94.1%** *(SAMPLE)* on well-lit images. The cause is domain shift, because the original training data is well lit. The architecture must stay unchanged so the CV75 speed result remains valid, so the improvement has to come from public training data and augmentation/training recipes.

---

## 3. Low-Light Data Strategy

### 3.1. Batch composition
| Share | Source (Public Only) | Purpose | Open issue |
| :--- | :--- | :--- | :--- |
| 50% | Well-lit: `WIDER FACE` (train) + `COCO-Face` (train) | Prevent catastrophic forgetting; keep AP at 93–95% | None; standard public data |
| 30% | Synthetic low-light generated from `WIDER FACE` (train) | Keeps 5-landmark labels; simulates 10 lux exposure & noise | Synthetic noise may differ from real low-light cameras |
| 20% | Real low-light: `DARK FACE` (train split, Hugging Face) | Closes the real-world low-light domain gap | Box labels only (verified: landmark loss is masked via `-1`); street/DSLR scenes may differ from indoor edge camera conditions |

### 3.2. Rationale
* **Well-lit share:** With `width = 0.13` the network has little spare capacity, so training only on dark images would likely lower normal-light AP.
* **Synthetic share:** `WIDER FACE` is large and fully labelled (with 5 landmarks), so it provides diverse dark samples cheaply while preserving landmark supervision.
* **Real share:** `DARK FACE` is the main public real-world low-light face dataset. Limiting it to 20% reduces overfitting to its specific street-night lighting distribution while injecting real low-light noise and contrast.

The 50/30/20 ratio is a starting hypothesis, not an established optimum; it will be tested against other ratios (Section 6).

### 3.3. Datasets (Public Online Sources Only)
| Dataset | Images used | Labels | Role |
| :--- | :--- | :--- | :--- |
| `WIDER FACE` (train) | 12,880 (filtered: faces ≥ 8 px) | Box + 5 landmarks | Well-lit (30% of batch) and source of synthetic low-light (30% of batch) |
| `COCO-Face` (train) | 12,000 (sampled from COCO 2017 train, disjoint from 5% eval) | Box only (landmarks set to `-1`) | Well-lit (20% of batch) |
| `DARK FACE` (Hugging Face) | 5,000 train / 1,000 val (disjoint split from 6,000 labelled) | Box only (verified; landmarks set to `-1`) | Real low-light (20% of batch) + public low-light validation (`DARK FACE val`) |

> *Auxiliary public evaluation:* `WIDER FACE val` (3,226 images) and a synthetic-darkened copy of `WIDER FACE val` can also be used to check Easy/Medium/Hard AP and landmark degradation across simulated brightness levels.

---

## 4. Work This Period
* **Synthetic low-light pipeline *(SAMPLE)*:** Implemented on-the-fly degradation on `WIDER FACE` images (normalized `[0, 1]`) using linear exposure scaling $k \sim \mathcal{U}(0.08, 0.25)$, gamma compression $\gamma \sim \mathcal{U}(1.8, 3.0)$, Poisson shot noise ($\alpha \sim \mathcal{U}(0.005, 0.025)$) + Gaussian read noise ($\sigma \sim \mathcal{U}(0.01, 0.04)$), $\pm 15\%$ RGB channel shift for AWB drift, and $3\times 3$ motion blur ($p = 0.25$).
* **50/30/20 batch sampler *(SAMPLE)*:** Implemented weighted domain sampling across public datasets only (30% `WIDER FACE` + 20% `COCO-Face` / 30% synthetic `WIDER FACE` / 20% `DARK FACE` train). Verified over 100 batches (batch size 32; 3,200 samples), yielding an empirical split of 49.9% / 30.0% / 20.1% with zero leakage from `DARK FACE val` or `COCO-Face 5%`.
* **Landmark loss masking *(VERIFIED IN CODEBASE)*:** Confirmed that `LoadFaceImagesAndLabels` (`utils/face_datasets.py`) accepts 15-column `.txt` labels with `-1` for missing landmarks, and `build_targets()` (`utils/loss.py`) generates `lks_mask = 0` for `< 0` entries so `WingLoss` only trains on `WIDER FACE` and synthetic samples.
* **Baseline low-light evaluation *(SAMPLE)*:** Evaluated the current `width = 0.13` checkpoint on public `COCO-Face 5%` and `DARK FACE val` (1,000 split).

> *Note: If no mixed training run has finished yet, keep only the baseline row below and state explicitly: "No mixed training run has finished this period."*

| Model | COCO-Face 5% AP | DARK FACE val AP |
| :--- | :--- | :--- |
| Baseline (width 0.13) | 94.1% *(SAMPLE)* | 71.5% *(SAMPLE)* |
| Mixed training 50/30/20 (public data) | [Pending / e.g. 93.8%] | [Pending / e.g. 88.2%] |

---

## 5. Risks and Mitigation
* **Normal-light AP drops below 93%:** Keep the 50% well-lit share; if still dropping, lower the learning rate or the low-light share.
* **Evaluation leakage:** Keep `DARK FACE val` (1,000 images, split by scene/cluster) and `COCO-Face 5%` strictly excluded from all training splits.
* **Public-to-target sensor gap:** Because only public datasets (`DARK FACE` + synthetic `WIDER FACE`) are available, `DARK FACE` night scenes may differ from the target CV75 camera's ISP and noise characteristics. Mitigate by evaluating across multiple synthetic darkness levels on `WIDER FACE val` and avoiding overfitting to `DARK FACE` alone.
* **Quantisation:** When converting to INT8 for CV75, build the calibration set from both well-lit (`WIDER FACE` / `COCO-Face`) and public low-light (`DARK FACE` + synthetic 10 lux) images (recommended: 60% well-lit / 40% low-light, 200–500 images) and re-verify AP after quantisation.

---

## 6. Plan for the Next Two Weeks
The full low-light goal is unlikely to be finished in two weeks, so this plan covers a first measurable result on public benchmarks.

| Week | Task | Done when |
| :--- | :--- | :--- |
| 1 | Evaluate the baseline on `DARK FACE val` and synthetic low-light `WIDER FACE val`; finish the synthetic pipeline and sampler | Baseline row in Section 4 is filled; sampler gives 50/30/20 on 100 checked batches |
| 2 | First mixed training run (public datasets); evaluate on `COCO-Face 5%` and `DARK FACE val` | Results table complete; `COCO-Face 5%` AP stays at least 93% |
| 2 (if time) | One ablation: 60/20/20 ratio (higher well-lit share) vs. 50/50/0 (synthetic-only low-light, without DARK FACE) | Comparison with the first run |

---

## 7. Questions for the Advisor
1. While working exclusively with public datasets, what AP target on `DARK FACE val` (or maximum AP gap relative to `COCO-Face 5%`) is expected for this milestone?
2. Will any internal CV75 camera dataset or target low-light benchmark be provided in a later phase, or should evaluation stay on public benchmarks (`DARK FACE val` + synthetic low-light)?
3. Is 5-point landmark output required on CV75, or are bounding boxes sufficient? This decides how to handle box-only public datasets (`DARK FACE`, `COCO-Face`).
