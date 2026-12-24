# Agentic nuclei segmentation

An agent that outlines every cell nucleus in a microscopy image, looks for its own mistakes, asks a
vision-language model (VLM) about the suspicious ones, changes its settings and tries again.

Course project for AID 401, Agentic Systems for Computer Vision.

![Four attempts of the agent on one test image](results/figures/report_loop_example.png)

*The fluorescence test image with the largest gain. The agent joins nuclei that were wrongly cut in
two. The mAP values come from the ground truth, which the agent never sees.*

## How it works

1. **Route.** A colour and brightness rule picks the image type: fluorescence, H&E or brightfield.
2. **Segment.** A classical pipeline (threshold, distance transform, watershed) outlines the nuclei.
3. **Flag.** Size and shape statistics mark objects that may be merged, split or missed nuclei.
4. **Verify.** Qwen3-VL-4B-Instruct sees zoomed crops of up to 8 possible merges and counts the nuclei
   in each. Splits are confirmed by the statistics alone, and missed nuclei are not acted on.
5. **Plan.** If an error is confirmed, the same model picks one new setting from a short list that fits
   the error type. The loop returns to step 2.

The loop stops when no error is confirmed, after 5 attempts, or when the planner stops or has no option
left. The result is the attempt with the fewest estimated errors. The first attempt is kept unless the
drop is clear (at least one error and at least 25%).

No segmentation model is trained or downloaded. We avoid Cellpose on purpose: its nuclear model was
trained on this dataset, so its test score would be inflated.

## Results

120 held-out test images: 98 fluorescence, 19 H&E, 3 brightfield. All tuning used 40 separate
development images. The agent was run on the test set once, after the code was frozen.

| System | mAP, fluorescence | mAP, all | Count error, all |
|---|---|---|---|
| B1: single VLM pass, count only | – | – | 15.1 |
| B2: fixed pipeline, run once | 0.515 | 0.456 | 6.5 |
| **Agent with VLM** | **0.525** | **0.469** | **5.7** |
| Agent without VLM (statistics, rule-based planner) | 0.534 | 0.473 | 5.9 |
| B3: oracle, best of 150 settings per image | 0.606 | 0.549 | 4.7 |

mAP is the 2018 Data Science Bowl metric, averaged over IoU thresholds 0.50 to 0.95. Count error is the
mean absolute error in the number of nuclei. B3 uses the ground truth, so it is an upper limit and not a
competitor.

- **Counting:** the agent is much closer than a single VLM pass (p < 0.001). Most of this gain comes from
  the pipeline itself.
- **Segmentation:** the gain over B2 is small. It is significant on all images (+0.013, p = 0.024) but not
  on fluorescence alone (+0.010, p = 0.19).
- **Role of the VLM:** it did not raise the score. The agent without it does at least as well. That version
  also has a different planner, so this is not a clean VLM on/off test.
- **Where the gain comes from:** on fluorescence, joining split nuclei improved 11 of 11 images.
  Separating merged nuclei worsened 12 of 21, because one new setting changes the whole image.

P-values are paired Wilcoxon tests, not corrected for multiple comparisons. All numbers are in `results/`.

## Quick start: the demo

The demo needs no GPU and no dataset. Five test images and their saved runs are in `demo/samples/`.
It needs Python 3.10 or newer.

```
git clone https://github.com/AykutKocak0/nuclei-segmentation-agent.git
cd nuclei-segmentation-agent
python -m pip install numpy scipy scikit-image pandas pillow opencv-python gradio
python demo/app.py
```

The page opens at `http://127.0.0.1:7860`.

- **Image** starts with the largest gain (`5c235b94`) and the largest loss (`e5a7b8a9`).
- **Attempt** steps through the loop. The star marks the attempt the agent chose.
- **Show ground-truth score** adds the mAP of each attempt.
- **Run live** runs the agent again. Without a GPU it uses the statistics only.

## Full setup

```
python -m pip install -r requirements.txt
python -m pytest -q tests
```

`torch`, `transformers` and `gradio` are only needed for the VLM and the demo. We ran the VLM on a Google
Colab T4 GPU.

### Data

We use the labelled training part of [BBBC038v1](https://bbbc.broadinstitute.org/BBBC038) with
[corrected masks](https://github.com/lopuhin/kaggle-dsbowl-2018-dataset-fixes) (CC0): 664 images and
28,986 nuclei. Put it in `data/stage1_train/`, which git ignores:

```
git clone https://github.com/lopuhin/kaggle-dsbowl-2018-dataset-fixes.git tmp_dsb
git -C tmp_dsb checkout 30354551efef351c1241da7c6d48cf938d76f02a
mv tmp_dsb/stage1_train data/stage1_train
```

| Image type | All | Dev | Test |
|---|---|---|---|
| Fluorescence | 541 | 28 | 98 |
| H&E | 107 | 6 | 19 |
| Brightfield | 16 | 6 | 3 |
| **Total** | **664** | **40** | **120** |

The split is in `data/splits.json` (seed 0, stratified by image type). The dataset does not name the image
type, so a rule assigned it and we checked every H&E and brightfield candidate by eye. The dataset also
does not say which images come from the same experiment, so similar images may be in both sets.

### Reproduce the results

Run from the repository root. Steps marked GPU load the VLM.

| Step | Command | Output |
|---|---|---|
| B1 (GPU) | `python scripts/run_b1.py --split test` | `results/b1.csv` |
| B2 | `python scripts/run_b2.py` | `results/b2.csv` |
| B3 | `python scripts/run_b3.py` | `results/b3.csv` |
| Agent (GPU) | `python scripts/run_agent.py --split test --resume` | `runs/agent/` |
| Agent without VLM | `python scripts/run_agent.py --split test --no-vlm` | `runs/agent_statsonly/` |
| Score a run | `python scripts/evaluate_runs.py runs/agent` | `results/agent.csv` |
| Score the other run | `python scripts/evaluate_runs.py runs/agent_statsonly` | `results/agent_statsonly.csv` |
| Summary and ablations | `python scripts/ablations.py` | `results/summary.csv`, `results/figures/` |
| Report tables | `python scripts/report_tables.py` | `results/paired_tests.csv` and others |
| Report figures | `python scripts/report_figures.py` | `results/figures/report_*.png` |

For a quick check without the dataset or a GPU, run the agent on three bundled development images:

```
python scripts/run_agent.py --fixtures --no-vlm --out-dir runs/quick_check
```

Tuning on the development set:

| Step | Command |
|---|---|
| Choose the default settings | `python scripts/grid_dev.py` |
| Build the bank of suspicious crops | `python scripts/make_crop_bank.py` |
| Measure the VLM on these crops (GPU) | `python scripts/critic_accuracy.py --variant all --modality all` |

## Repository

| Path | Content |
|---|---|
| `config.py` | Default settings, parameter ranges and limits |
| `src/data.py` | Loads images, masks and the split |
| `src/tools.py` | Image type rule, segmentation, flagging, crops |
| `src/vlm.py` | VLM calls with cache, verification, planner |
| `src/agent.py` | Agent loop, stopping rule, final selection, logs |
| `src/metrics.py` | mAP, F1, count error, error labels |
| `scripts/` | Baselines, runs, ablations, tables and figures |
| `demo/` | Gradio demo with bundled samples |
| `results/` | Result tables and figures |
| `tests/` | Unit tests |

Code comments and `docs/README_vlm.md` are in Turkish.

## Team

| Member | Main parts |
|---|---|
| Aykut Koçak | Data and split, metrics, agent loop, ablations and result tables |
| Elif Ezgi Sert | Segmentation tool, error flags, baselines B2 and B3, demo |
| Bekir Cihat Haşimoğlu | VLM verification and planner, baseline B1, critic accuracy, GPU runs, error analysis, extended parameter grid and final default settings |

## Limitations and next step

- One setting applies to the whole image, so fixing one error can damage healthy nuclei.
- The critic can miss new errors. On the worst test image, the score fell from 0.558 to 0.367.
- H&E and brightfield scores are low (0.219 and 0.238), and only 3 test images are brightfield.
- Next step: re-segment only the wrong region.
