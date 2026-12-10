# CropGuard AI — COMP 263 Group 2

Classify leaf images from Apple, Grape, Potato, and Tomato into the 21 categories in the submitted group proposal. The project compares a custom CNN, unsupervised autoencoder pretraining, and MobileNetV2 transfer learning against scratch training.

The GitHub repository contains source code, tests, the Colab notebook and project documentation. Downloaded datasets, trained checkpoints and detailed run artifacts are excluded from Git. The full submission ZIP retains those generated model/result artifacts; alternatively, use the reproduction commands below to generate them locally. The recorded results table summarizes the completed study.

The final assignment deadline rechecked in Luminate on December 10 is **December 17, 2026, 11:59 p.m. EST**. The final report is limited to four pages in IEEE conference format; the presentation is at most ten minutes plus five minutes of questions. This repository prepares the work; submission is a separate action.

The course calendar and Peer Evaluation overview also list **Peer Evaluation** for December 17 at 11:59 p.m. EST. All eight available course announcements were checked on December 10; none gave the final presentation slot. Royian confirmed the presentation is next week (December 14–20); the exact day/time is still to be confirmed. The November 20 announcement concerns the earlier proposal.

The brief separately requires each student to submit a survey report on every other group's presentation. It does not specify the survey form or a separate deadline. Do not assume this is the same task as the calendar's Peer Evaluation item. Use `docs/presentation_survey_template.txt` for observation notes and confirm the instructor's required submission format/location.

## Recorded results

The completed study retained 25,200 images: 17,640 training, 3,784 validation and 3,776 held-out test images. All eleven fits ran on an NVIDIA GeForce RTX 2070. The five fixed finalists produced these test results:

| Finalist | Accuracy | Macro-F1 | Total fit time | Classifier epochs |
|---|---:|---:|---:|---:|
| Selected wider CNN | 86.44% | 86.34% | 122.0 s | 8 |
| Autoencoder-pretrained encoder | 84.75% | 84.70% | 310.3 s | 8 |
| Matched random encoder | 78.52% | 78.11% | 90.7 s | 8 |
| Frozen ImageNet MobileNetV2 | 91.31% | 91.28% | 126.8 s | 8 |
| MobileNetV2 from scratch | 4.77% | 0.43% | 364.7 s | 4 |

Source: `results/full/test_comparison.csv`. Autoencoder transfer time includes 219.8 seconds of reconstruction pretraining. The scratch MobileNet run stopped early and restored epoch 1 because validation loss worsened; it did not converge to a useful classifier under this setup. The report discusses this limitation. These are single-seed, short-budget results on the prepared dataset, not evidence of field reliability or a general ranking of architectures.

Autoencoder pretraining improved its matched control's test macro-F1 by 6.59 percentage points with additional compute. Frozen ImageNet transfer achieved the highest test macro-F1 among the five planned finalists. Detailed histories, confusion matrices and predictions are included for checking these findings.

## Team and agreed responsibilities

These are the assignments in the submitted proposal, not a claim that each person has already completed the work. Each member should review and explain their section and confirm actual contributions in the report.

| Member | Primary responsibility | Support |
|---|---|---|
| Harsimerdeep Singh | Dataset, preprocessing, custom CNN, final integration | Royian supports data/CNN; Syed supports integration |
| Syed Hussain | Autoencoder and encoder transfer | Mohammed |
| Royian Chowdhury | MobileNetV2 and ImageNet transfer learning | Harsimerdeep |
| Mohammed Badruddin Saad | Evaluation and model comparison | Syed |

All four members contribute to the report and presentation. Add student IDs only if your instructor requires them; none were supplied here.

## Setup

Use Python 3.11 or 3.12 and an isolated environment. The recorded Linux study used Python 3.11.13; the example below creates a Python 3.12 Windows environment. In PowerShell, from this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --help
```

The commands below use `python`; substitute `.\.venv\Scripts\python.exe` if the environment is not activated. Modern TensorFlow uses CPU on native Windows. Use an existing NVIDIA-enabled Docker/WSL2 setup or a GPU Colab runtime for the full study. See the included notebook for Colab. Verify the actual device with:

```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

## Dataset and split

The agreed source is [New Plant Diseases Dataset on Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset). Download it from that page, or run:

```powershell
python run.py download
```

The command prints the extracted dataset location. Do not put Kaggle tokens in this repository. The archive is about 2.70 GiB. `scripts/organize_kaggle.py` accepts either the downloaded ZIP or the extracted dataset directory:

```powershell
python scripts/organize_kaggle.py --source "PATH_TO_ZIP_OR_EXTRACTED_DATA" --output data/leaf21
python run.py prepare --data-dir data/leaf21 --groups data/leaf21/source_groups.csv --max-per-class 1200
python run.py verify --manifest data/prepared/manifest.csv
```

The organizer selects the exact 21 approved classes and collapses repeated copies of the dataset in its archive. It combines Kaggle's original train/valid folders because source-image families overlap between them. A strict UUID prefix identifies augmented siblings; they remain together in one split. The preparation code removes exact decoded RGB duplicates, rejects conflicting labels, selects whole groups up to 1,200 images per class, then makes deterministic approximately 70/15/15 train/validation/test splits. Exact counts, exclusions, group IDs and the fingerprint are saved in `dataset_summary.json`, `manifest.csv`, `duplicates.csv` and `excluded.csv`.

This controls original-image augmentation families. It does not establish physical-leaf or farm independence, and it does not prove field performance. The complete source audit and limitations are in `docs/dataset_notes.txt`. Never make a new random split for each model.

For another computer, copy the organized dataset and prepared files, then relocate the existing manifest without changing its membership:

```powershell
python run.py rebase --manifest data/prepared/manifest.csv --data-dir "NEW_LEAF21_LOCATION" --output data/relocated/manifest.csv
```

The tool rechecks image hashes and copies the class map. Point training at the relocated manifest/classes pair. Keep the original preparation and exclusion audits as well.

For the supplied ZIP, `data/prepared/manifest.csv` records Linux paths from the original run. Rebase it before any new training/evaluation on another computer; saved-model prediction does not require rebasing. For example, use `--manifest data/relocated/manifest.csv --classes data/relocated/classes.json --output results/reproduction` with both `train` and `evaluate`.

## Run the experiments

```powershell
python run.py train --config configs/experiments.json --output results/full
python run.py evaluate --config configs/experiments.json --output results/full
```

`train` uses training and validation images only. Each checkpoint is chosen by validation loss; the CNN variant is selected by validation macro-F1, then lower cross-entropy as a tie-breaker. `evaluate` tests the fixed five finalists only after training. Do not tune settings using those test results.

The recorded study uses seed 42, 128×128 RGB inputs, batch size 32, at most eight epochs per fit, and early-stopping patience three. This is a budget-limited comparison, not a convergence claim. Six CNN runs compare the baseline with one change at a time: depth, width, dropout, batch normalization, or SGD instead of Adam at the same initial learning rate. The autoencoder learns training-image reconstruction without labels, then transfers its encoder into a fully trainable classifier; an identical random encoder classifier is the control. Both classifier heads use the same seeded initialization. MobileNetV2 compares a frozen ImageNet base with a fully trainable random base, using the same head and [-1,1] preprocessing. That pair compares two training strategies; initialization and trainability both differ.

Use a new results directory when changing data, source code, seed, TensorFlow version, or configuration. Completed compatible fits are reused. Interrupted fits restart from their seed; they do not silently resume with an unknown optimizer state. Each model directory includes `best.keras`, ordered `classes.json`, model summary, history, validation metrics, and timing. Final testing produces `test_summary.json`, `test_comparison.csv`, per-class reports, labeled confusion matrices, and predictions. Autoencoder transfer time includes its unsupervised pretraining cost. Training time excludes data preparation, model construction/downloads and post-fit plotting/scoring; it includes fit, validation passes and checkpoint writes.

Resume under the recorded environment. The measured run uses Keras 3.11.2, pinned in `requirements.txt`; preserve `environment-lock.txt` for exact Linux package versions. Use a new results directory after changing Keras, hardware, or other numerical dependencies. Automatic provenance guards cover source, split, class order, configuration and TensorFlow version; they do not prove identical performance across every hardware/library combination.

### Royian's MobileNet component

`leaf_project/models.py:build_mobilenet` implements both versions. To run just this pair in an independent folder, copy `configs/experiments.json`, set `experiments` to `["mobilenet"]`, and use that same copied configuration for both `train` and `evaluate`. Use the shared prepared manifest and class mapping. Keep your teammate's measured results separate unless their dataset fingerprint, split, preprocessing, training budget, and hardware timing scope match.

### Existing Docker GPU setup

The included helper installs plotting/image dependencies and pinned compatible cuDNN 9.3/cuBLAS libraries, restarts Python with their library paths, verifies GPU registration, relocates the existing split, trains all experiments, evaluates the frozen finalists, and records the environment. It writes results to the mounted project folder:

```powershell
docker run --rm --gpus all --name comp263-cropguard -e TF_FORCE_GPU_ALLOW_GROWTH=true --mount "type=bind,source=ABSOLUTE_PROJECT_FOLDER,target=/work" --mount "type=bind,source=ABSOLUTE_LEAF21_FOLDER,target=/dataset,readonly" -w /work tensorflow/tensorflow:2.20.0-gpu python scripts/container_train.py
```

Only use this after `prepare` has created `data/prepared/manifest.csv`. GPU memory growth is enabled; another application's GPU use can still cause an out-of-memory error. If the batch size must change, use a new output directory and record the new budget for all models.

For a fresh reproduction, append `--output results/docker_reproduction` after `scripts/container_train.py` (and any `--archive` argument). The helper pins TensorFlow/Keras compatibility and refuses an existing output folder recorded on a different GPU. Preserve the original `results/full` evidence.

To perform extraction and preparation inside Linux as well (faster than writing many small images through a Windows filesystem), mount the ZIP instead and use the archive mode:

```powershell
docker run --rm --gpus all --name comp263-cropguard -e TF_FORCE_GPU_ALLOW_GROWTH=true --mount "type=bind,source=ABSOLUTE_PROJECT_FOLDER,target=/work" --mount "type=bind,source=ABSOLUTE_DATASET_ZIP,target=/source/dataset.zip,readonly" -w /work tensorflow/tensorflow:2.20.0-gpu python scripts/container_train.py --archive /source/dataset.zip
```

Archive mode writes the same prepared manifest and source audits to `data/prepared`. Its image paths point to temporary container storage; after the container exits, reproduce the organized images from the original ZIP and use `rebase` to reuse that exact split on another machine.

## Classify a leaf image

```powershell
python run.py predict --model results/full/mobilenet_imagenet/best.keras --image "PATH_TO_LEAF_IMAGE" --classes data/prepared/classes.json
```

The saved model embeds preprocessing. The command verifies the exact class order, then returns the top three labels and softmax scores. This educational model covers the selected dataset classes; its scores are not calibrated certainty or a field diagnosis.

For a ready-to-run demonstration, replace the image argument with `examples/apple_leaf.jpg`. It is one Apple healthy image from the validation partition, with exact provenance in `examples/source.json`. The demonstration is not an additional evaluation or an external field example.

## Verify and prepare the deliverables

```powershell
python -m unittest discover -s tests -v
```

Tests exercise duplicate/augmentation grouping, reproducible splits, rebasing, altered-image rejection, CLI wiring, numerical metrics, model serialization, and real one-epoch synthetic training/evaluation. Synthetic fixtures are software tests and are never research results. The offline MobileNet smoke test mocks only the ImageNet download; actual study training must retrieve real ImageNet weights.

The final package should include source, this README, dependency files, the four-page IEEE report, presentation, and complete generated evidence under `results`. Keep raw datasets, local environments, caches and credentials out of the submission ZIP. Preserve manifest and source audits. Include or provide the trained models according to your instructor's size limit. The report generator and presentation outline explicitly distinguish measured results from work still awaiting execution or group review.

The official report is `docs/report/analysis_report.pdf`; its editable IEEEtran source and evidence audit are beside it. To regenerate it after a completed study, install Tectonic and provide the full executable path:

```powershell
python scripts/build_report.py --prepared data/prepared --results results/full --output docs/report --status measured --tectonic "PATH_TO_TECTONIC_EXECUTABLE"
python scripts/package_project.py --output "PATH_TO_SUBMISSION_ZIP"
```

The report generator refuses incomplete measurements and enforces the four-page limit. Inspect every page after regeneration. Packaging requires the compiled measured report and verifies that its input evidence has not changed. The editable presentation link is in `docs/presentation_link.txt`; `docs/presentation_outline.txt` supplies the rehearsal script. The assignment lists slides as a separate presentation requirement, so the ZIP includes the link and script rather than a slide export.

After visual inspection, record `visual_review_completed: true` and the current PDF's SHA-256 as `reviewed_pdf_sha256` in `docs/report/report_build.json`. The packager rejects an unreviewed or changed PDF, modified evidence, or missing/modified trained checkpoints. Report evidence paths are project-relative so the reviewed package can be relocated. The latest audit and remaining group actions are in `docs/submission_readiness.txt`.

## Sources

- [Submitted proposal and final assignment in Luminate](https://luminate.centennialcollege.ca/ultra/courses/_44389_1/outline)
- [Keras MobileNetV2 API](https://keras.io/api/applications/mobilenet/mobilenet_models/)
- [Keras transfer-learning guide](https://keras.io/guides/transfer_learning/)
- [MobileNetV2 paper](https://arxiv.org/abs/1801.04381)
- [TensorFlow installation and Windows GPU support](https://www.tensorflow.org/install/pip)
- [IEEE conference manuscript templates](https://www.ieee.org/conferences/publishing/templates)
