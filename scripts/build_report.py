"""Build an evidence-bound two-column report preview and editable IEEEtran source.

Run with the bundled Python (ReportLab and pypdf), from the project directory:
  python scripts/build_report.py --prepared data/prepared --results results/full \
      --output docs/report --status auto

Missing measurements remain explicit; --status measured requires complete final
evaluation evidence. analysis_report_preview.pdf is a compact IEEE-style preview.
Add --tectonic /path/to/tectonic.exe to compile the official conference-class
analysis_report.pdf from the .tex source. Both layouts enforce a four-page limit;
the latest generated PDF still requires visual review before delivery.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether


PROJECT = Path(__file__).resolve().parents[1]
AUTHORS = ["Harsimerdeep Singh", "Mohammed Badruddin Saad", "Royian Chowdhury", "Syed Hussain"]
TITLE = "CropGuard AI: Leaf Disease Classification with Three Deep Learning Approaches"
REFERENCES = [
    ("Samir Bhattarai, New Plant Diseases Dataset, Kaggle, version 2, 2018.", "https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset"),
    ("S. P. Mohanty, D. P. Hughes, and M. Salathe, Using Deep Learning for Image-Based Plant Disease Detection, Frontiers in Plant Science, vol. 7, 2016.", "https://doi.org/10.3389/fpls.2016.01419"),
    ("M. Sandler et al., MobileNetV2: Inverted Residuals and Linear Bottlenecks, CVPR, pp. 4510-4520, 2018.", "https://arxiv.org/abs/1801.04381"),
    ("Keras, MobileNetV2 API and preprocessing documentation.", "https://keras.io/api/applications/mobilenet/mobilenet_models/"),
    ("PlantVillage, Original images and physical-leaf grouping metadata.", "https://github.com/spMohanty/PlantVillage-Dataset"),
    ("IEEE, Conference manuscript templates.", "https://www.ieee.org/conferences/publishing/templates.html"),
]
LABELS = {
    "encoder_pretrained": "AE-pretrained encoder", "encoder_random": "Random encoder",
    "mobilenet_imagenet": "MobileNetV2 transfer", "mobilenet_scratch": "MobileNetV2 scratch",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def number(value, digits=3) -> str:
    if value is None or value == "":
        return "Pending"
    return f"{float(value):.{digits}f}"


def model_label(name: str) -> str:
    return LABELS.get(name, "CNN " + name[4:].replace("_", " ") if name.startswith("cnn_") else name)


def audit_source_key(path: Path) -> str:
    """Keep evidence references portable when the source is in this project."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _validate_metrics(rows: list[dict]) -> None:
    seen = set()
    for row in rows:
        if not row.get("model") or row["model"] in seen:
            raise ValueError("Missing or repeated model name in measured results.")
        seen.add(row["model"])
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            value = float(row[key])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {key} for {row['model']}")
        for key in ("train_seconds", "total_training_seconds"):
            if key in row and (not math.isfinite(float(row[key])) or float(row[key]) < 0):
                raise ValueError(f"Invalid timing for {row['model']}")


def load_evidence(prepared: Path, results: Path, status: str) -> dict:
    data = read_json(prepared / "dataset_summary.json")
    train = read_json(results / "training_summary.json")
    test = read_json(results / "test_summary.json")
    provenance = read_json(results / "provenance.json")
    environment = read_json(results / "environment.json")
    config = provenance.get("config") or read_json(PROJECT / "configs/experiments.json")
    test_rows = test.get("models", [])
    _validate_metrics(test_rows)
    if train and test and train.get("fingerprint") != test.get("fingerprint"):
        raise ValueError("Training and test evidence fingerprints differ.")
    if provenance and train and provenance.get("fingerprint") != train.get("fingerprint"):
        raise ValueError("Provenance and training fingerprints differ.")
    if data and provenance and data.get("manifest_fingerprint") != provenance.get("manifest_fingerprint"):
        raise ValueError("Prepared dataset does not match the recorded training manifest.")
    if test and data and test.get("test_images") != data.get("split_counts", {}).get("test"):
        raise ValueError("Test evaluation count differs from the prepared test partition.")
    required = {"encoder_pretrained", "encoder_random", "mobilenet_imagenet", "mobilenet_scratch"}
    actual = {row["model"] for row in test_rows}
    completed = bool(data and train and test and required <= actual and
                     len([name for name in actual if name.startswith("cnn_")]) == 1 and
                     len(actual) == 5 and actual == set(train.get("finalists", [])))
    if status == "measured" and not completed:
        raise ValueError("--status measured needs dataset summary, training summary and all five frozen test finalists.")
    validation = []
    if (results / "validation_comparison.csv").is_file():
        with (results / "validation_comparison.csv").open(encoding="utf-8-sig", newline="") as source:
            validation = list(csv.DictReader(source))
        _validate_metrics(validation)
    return dict(data=data, train=train, test=test, test_rows=test_rows, config=config,
                provenance=provenance, environment=environment, validation=validation,
                completed=completed, draft=(status == "draft" or not completed))


def make_content(evidence: dict) -> dict:
    d, t, c = evidence["data"], evidence["test"], evidence["config"]
    rows = evidence["test_rows"]
    draft = evidence["draft"]
    sections = []
    add = lambda title, paragraphs, tables=None: sections.append({"title": title, "paragraphs": paragraphs, "tables": tables or []})
    status_line = "DRAFT - awaiting complete experiments and team review" if draft else "Measured results - provisional contribution draft"
    abstract = (
        "CropGuard AI compares a custom convolutional neural network (CNN), unsupervised convolutional-autoencoder pretraining, "
        "and MobileNetV2 transfer learning for 21 leaf-image classes from four crops. The study controls known augmentation "
        "families when partitioning the approved Kaggle dataset and uses validation data to select models. "
    )
    if evidence["completed"]:
        best = max(rows, key=lambda row: row["macro_f1"])
        abstract += (f"The recorded run evaluates five frozen finalists on {t['test_images']:,} held-out images. "
                     f"The highest observed test macro-F1 is {best['macro_f1']:.3f} for {model_label(best['model'])}. "
                     "These single-seed, budget-limited measurements do not establish field performance or full model convergence.")
    else:
        abstract += "Final measured comparisons are pending; no accuracy or improvement is claimed in this draft."

    add("I. Introduction", [
        "The project investigates whether leaf photographs can support recognition of crop/disease categories. Its scope is closed-set image classification for Apple, Grape, Potato and Tomato, including healthy categories. A prediction identifies one of the selected dataset labels; it does not establish a field diagnosis or prescribe treatment.",
        "The research questions are whether custom CNN design changes improve validation performance, whether label-free reconstruction pretraining helps an otherwise matched classifier, and how an ImageNet-initialized MobileNetV2 transfer pipeline compares with training its architecture from scratch. MobileNetV2 is an established efficient architecture using inverted residuals and linear bottlenecks [3], rather than a claim to the current best plant-disease system.",
    ])

    dataset = [
        "The approved source is the New Plant Diseases Dataset on Kaggle [1], an offline-augmented derivative of PlantVillage [2], [5]. The complete source has 38 classes; this project retains 21 categories across the four selected crops. An archive-directory audit found 48,799 selected images in one copy and two repeated dataset roots. The organizer collapses matching archive copies before preparation.",
        "The source audit identified 24,638 original-image UUID families; 5,075 occur in both supplied train and validation directories. The project therefore combines those directories and partitions whole UUID families anew, targeting 70% training, 15% validation and 15% test. Exact decoded-RGB duplicates are also merged. The separate 33-image demonstration folder is excluded from quantitative evaluation.",
    ]
    if d:
        sc = d["split_counts"]
        dataset.append(f"The saved preparation audit retains {d['unique_images']:,} images after removing {d['duplicates_removed']:,} exact duplicates and applying the recorded whole-group sampling policy (cap per class: {d.get('max_per_class') or 'none'}). Actual counts are {sc['train']:,} training, {sc['validation']:,} validation and {sc['test']:,} test images. The preparation seed is {d['seed']}; all experiments use this shared manifest.")
    else:
        dataset.append("Actual retained counts, class balance and final split sizes are pending the preparation audit. The proposed cap is 1,200 images per class, selected as complete UUID families; this is not an observed sample count.")
    dataset.append("UUIDs identify source photographs, not physical leaves. Separate photographs of one leaf may retain distinct UUIDs. Original physical-leaf metadata are incomplete or ambiguous for part of this derivative; physical-leaf independence is therefore not established. This limitation remains after known augmentation-family separation.")
    add("II. Dataset and Partitioning", dataset)

    filters = c.get("encoder_filters", [32, 64, 128])
    cnn_variants = c.get("cnn_variants", [])
    training_word = "recorded" if evidence["provenance"] else "planned"
    methodology = [
        f"All models accept RGB images resized to {c.get('image_size', 128)} by {c.get('image_size', 128)} pixels. CNN and autoencoder inputs are scaled to [0,1]; MobileNetV2 uses [-1,1], consistent with its documented preprocessing [4]. When enabled, online augmentation applies only to training images. Labels and normalization are shared within each comparison.",
        "A. Supervised learning. The custom CNN uses 3 by 3 convolutions, ReLU activations and max pooling, followed by global average pooling, a 128-unit dense head and a 21-class softmax. The ablation plan changes depth, filter widths, dropout, batch normalization and optimizer while preserving the split. The CNN finalist is selected by highest validation macro-F1, with cross-entropy and then model name resolving ties. Checkpoints within a run are selected by validation loss.",
        f"B. Unsupervised learning. A convolutional autoencoder with encoder widths {filters} reconstructs training images without class labels. Its upsampling decoder predicts normalized RGB pixels using mean-squared reconstruction error. The pretrained encoder is transferred to a classifier and compared with the same encoder architecture initialized randomly; both downstream encoders remain trainable. Autoencoder pretraining time is included in that pipeline's total training time.",
        f"C. Established architecture. Both MobileNetV2 variants use width multiplier {c.get('mobile_alpha', 1.0)}, the same head and input scaling. The ImageNet version freezes the base and trains the new head; the scratch version initializes the base randomly and trains every layer. Thus initialization and trainability both change: the measured difference is a pipeline comparison, not a causal estimate of pretrained weights alone [3], [4].",
        f"D. Training protocol. The {training_word} configuration uses seed {c.get('seed', 42)}, batch size {c.get('batch_size', 32)}, at most {c.get('epochs', 'pending')} classifier epochs and {c.get('autoencoder_epochs', 'pending')} reconstruction epochs, with early-stopping patience {c.get('patience', 'pending')}. Adam learning rate is {c.get('learning_rate', 'pending')}; the SGD comparison uses {c.get('sgd_learning_rate', 'pending')} with momentum 0.9. SGD may converge more slowly under this shared short budget, so a validation difference does not establish general optimizer superiority. This is a budget-limited single-seed experiment, not evidence that all architectures reached convergence.",
        "Accuracy is the fraction of correct predictions. Macro precision, recall and F1 average the corresponding per-class measures with equal class weight; undefined class ratios are assigned zero. Validation controls selection; the five finalists are frozen before final test evaluation. Full per-class metrics, confusion matrices, histories, prediction files and timing logs are retained under results.",
        "Reported times cover each listed classifier's fit, including validation passes and checkpoint writes; the autoencoder-transfer row also includes unsupervised fit. They exclude data preparation, model construction and weight downloads, post-fit analysis, historical ImageNet pretraining, and the other CNN search runs. They are per-pipeline measured fit costs, not total project or lifetime pretraining costs.",
    ]
    if cnn_variants:
        descriptions = []
        for variant in cnn_variants:
            details = f"{variant['name']}: filters {variant['filters']}, {variant['optimizer']}"
            if variant.get("dropout"):
                details += f", dropout {variant['dropout']}"
            if variant.get("batch_norm"):
                details += ", batch normalization"
            descriptions.append(details)
        methodology.insert(2, "Configured CNN variants are " + "; ".join(descriptions) + ". Omitted dropout and batch normalization are disabled.")
    if evidence["environment"]:
        env = evidence["environment"]
        devices = ", ".join(device.get("type", "unknown") for device in env.get("devices", []))
        gpu_names = ", ".join(gpu.get("device_name", "unrecorded GPU") for gpu in env.get("gpu_details", []))
        methodology.append(f"The recorded environment uses Python {env.get('python', 'unrecorded')} and TensorFlow {env.get('tensorflow', 'unrecorded')}; available device types: {devices or 'unrecorded'}. GPU: {gpu_names or 'not recorded'}. Timing comparisons apply to this recorded environment.")
    add("III. Methodology", methodology)

    expected = evidence["train"].get("finalists") or ["cnn_selected", "encoder_pretrained", "encoder_random", "mobilenet_imagenet", "mobilenet_scratch"]
    lookup = {row["model"]: row for row in rows}
    table_rows = []
    for name in expected:
        row = lookup.get(name, {})
        table_rows.append([model_label(name), *[number(row.get(key)) for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")], number(row.get("total_training_seconds"), 1)])
    tables = [{"caption": "Table I. Held-out test metrics for frozen finalists. P/R/F1 are macro averages; time is measured fit seconds, including AE pretraining where applicable. Timing scope is defined in Section III." + (" Pending cells are not measurements." if not evidence["completed"] else ""),
               "headers": ["Model", "Acc.", "P", "R", "F1", "Time(s)"], "rows": table_rows}]
    result_text = []
    if evidence["completed"]:
        best = max(rows, key=lambda row: row["macro_f1"])
        result_text.append(f"Among the five recorded finalists, {model_label(best['model'])} has the highest test macro-F1 ({best['macro_f1']:.3f}), with accuracy {best['accuracy']:.3f}. This is a descriptive comparison on the held-out partition; no significance claim is supported by this single run.")
        ae_diff = lookup["encoder_pretrained"]["macro_f1"] - lookup["encoder_random"]["macro_f1"]
        mobile_diff = lookup["mobilenet_imagenet"]["macro_f1"] - lookup["mobilenet_scratch"]["macro_f1"]
        result_text.append(f"Autoencoder pretraining changes test macro-F1 by {ae_diff:+.3f} relative to the matched random encoder. The frozen ImageNet MobileNetV2 pipeline changes macro-F1 by {mobile_diff:+.3f} relative to full scratch training. These observed differences include the specified training budget and, for MobileNetV2, the difference in trainable layers.")
        runs = {run["name"]: run for run in evidence["train"].get("experiments", [])}
        if "mobilenet_scratch" in runs:
            scratch = runs["mobilenet_scratch"]
            result_text.append(f"Scratch MobileNetV2 ran {scratch['epochs_run']} of at most {scratch['max_epochs']} epochs and selected epoch {scratch['best_epoch']} by lowest validation loss. Its result reflects the shared short budget and early-stopping rule as well as random initialization and full-base training. It does not establish general inferiority of this architecture or scratch learning.")
            matrix = lookup["mobilenet_scratch"].get("confusion_matrix", [])
            class_names = d.get("classes", [])
            if len(matrix) == len(class_names) and matrix:
                predicted_counts = [sum(row[index] for row in matrix) for index in range(len(class_names))]
                used = [index for index, count in enumerate(predicted_counts) if count]
                if len(used) == 1:
                    label = class_names[used[0]].replace("___", ": ").replace("_", " ")
                    result_text.append(f"Its saved test confusion matrix assigns all {sum(predicted_counts):,} images to {label}. This single-class prediction collapse explains the weak observed accuracy and macro-F1 in this run.")
        if "autoencoder" in runs:
            autoencoder = runs["autoencoder"]
            mse = autoencoder.get("validation", {}).get("mse")
            if mse is not None:
                if not math.isfinite(float(mse)) or float(mse) < 0:
                    raise ValueError("Invalid measured autoencoder reconstruction error.")
                result_text.append(f"The autoencoder checkpoint has validation reconstruction MSE {float(mse):.5f} on normalized RGB images. Reconstruction error measures a different objective from disease classification; the matched-encoder macro-F1 comparison is the evidence for downstream usefulness.")
        matrix = best.get("confusion_matrix", [])
        names = d.get("classes", [])
        pairs = sorted(((int(value), i, j) for i, matrix_row in enumerate(matrix) for j, value in enumerate(matrix_row) if i != j and value), reverse=True)
        if pairs and len(matrix) == len(names):
            descriptions = [f"{names[i].replace('___', ': ')} predicted as {names[j].replace('___', ': ')} ({count})" for count, i, j in pairs[:2]]
            result_text.append(f"The largest off-diagonal confusion counts for {model_label(best['model'])} are " + "; ".join(descriptions) + ". Counts reflect this test partition and should be interpreted alongside per-class support.")
    else:
        result_text.append("The final five-model test evaluation is incomplete. Table I preserves explicit pending entries rather than estimating scores. No model ranking or pretraining benefit can be concluded until the saved final evaluation is available.")
    ablations = [row for row in evidence["validation"] if row["model"].startswith("cnn_")]
    if ablations:
        tables.append({"caption": "Table II. Custom-CNN validation ablations. These scores support selection and are not test-set results.",
                       "headers": ["Variant", "Val. accuracy", "Val. macro-F1"],
                       "rows": [[model_label(row["model"]), number(row["accuracy"]), number(row["macro_f1"])] for row in ablations]})
        winner = max(ablations, key=lambda row: (float(row["macro_f1"]), -float(row.get("cross_entropy", 0))))
        result_text.append(f"The largest recorded CNN validation macro-F1 is {float(winner['macro_f1']):.3f}, from {model_label(winner['model'])}. The full ablation log is retained to show unsuccessful as well as successful changes.")
    else:
        result_text.append(f"The configuration defines {len(cnn_variants)} custom-CNN variants. Their measured ablation table will be inserted from validation_comparison.csv when those runs finish.")
    add("IV. Results and Analysis", result_text, tables)
    add("V. Limitations and Next Steps", [
        "The evaluation is limited to the selected, sampled Kaggle derivative. Known UUID-family separation reduces augmentation leakage but does not prove physical-leaf independence. Controlled acquisition backgrounds may provide shortcuts, and there is no independent field-image evaluation. The model should not be presented as a validated crop diagnosis product.",
        "One seed and a short epoch budget do not quantify run-to-run variance, statistical significance or convergence. Unequal frozen/trainable parameter counts and different pretraining costs affect the comparisons. Follow-up work should validate physical-leaf groups, repeat several seeds, allocate longer budgets where learning curves justify them, and test independently acquired field images before drawing deployment conclusions.",
    ])
    add("VI. Contribution", [
        "Provisional contribution draft, based on the submitted proposal's role split: the following responsibilities are not verified claims of completed human work. Each member must confirm or correct their actual contribution before submission.",
        "Harsimerdeep Singh: primary dataset preparation, preprocessing, custom CNN, final integration and testing; secondary MobileNet/transfer work. Royian Chowdhury: primary MobileNet/transfer learning; secondary dataset preparation, preprocessing and custom CNN. Syed Hussain: primary autoencoder; secondary evaluation/comparison, final integration and testing. Mohammed Badruddin Saad: primary evaluation/comparison; secondary autoencoder. All four members are assigned the report and presentation.",
    ])
    return {"title": TITLE, "authors": AUTHORS, "status": status_line, "draft": draft,
            "abstract": abstract, "sections": sections, "references": REFERENCES,
            "generated_utc": datetime.now(timezone.utc).isoformat()}


def latex_escape(text: str) -> str:
    mapping = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(mapping.get(char, char) for char in text)


def write_tex(content: dict, path: Path) -> None:
    lines = [r"\documentclass[conference]{IEEEtran}", r"\usepackage[T1]{fontenc}", r"\usepackage{booktabs}", r"\usepackage{tabularx}", r"\usepackage{graphicx}", r"\usepackage{placeins}", r"\usepackage{url}", r"\usepackage[hidelinks]{hyperref}",
             r"\title{" + latex_escape(content["title"]) + "}",
             r"\author{\IEEEauthorblockN{" + ", ".join(content["authors"][:2]) + r"\\" + ", ".join(content["authors"][2:]) + r"}\IEEEauthorblockA{Centennial College\\COMP 263 Group Project}}",
             r"\begin{document}", r"\maketitle", r"\begin{center}\small\textbf{" + latex_escape(content["status"]) + r"}\end{center}",
             r"\begin{abstract}" + latex_escape(content["abstract"]) + r"\end{abstract}"]
    for section in content["sections"]:
        title = re.sub(r"^[IVX]+\. ", "", section["title"])
        lines.append(r"\section{" + latex_escape(title) + "}")
        lines.extend(latex_escape(paragraph) + "\n" for paragraph in section["paragraphs"])
        for table in section["tables"]:
            columns = len(table["headers"])
            lines.extend([r"\begin{table}[ht]\centering\footnotesize",
                          r"\caption{" + latex_escape(re.sub(r"^Table [IVX]+\. ", "", table["caption"])) + "}",
                          r"\begin{tabularx}{\columnwidth}{@{}X" + "r" * (columns-1) + "@{}}", r"\toprule",
                          " & ".join(latex_escape(value) for value in table["headers"]) + r" \\\midrule"])
            lines.extend(" & ".join(latex_escape(str(value)) for value in row) + r" \\" for row in table["rows"])
            lines.extend([r"\bottomrule\end{tabularx}", r"\end{table}"])
        for figure in section.get("figures", []):
            lines.extend([r"\begin{figure}[ht]\centering",
                          r"\includegraphics[width=\columnwidth]{" + figure["vector"] + "}",
                          r"\caption{" + latex_escape(figure["caption"]) + "}", r"\end{figure}"])
    lines.extend([r"\FloatBarrier", r"\begin{thebibliography}{6}"])
    for i, (text, url) in enumerate(content["references"], 1):
        lines.append(r"\bibitem{ref" + str(i) + "}" + latex_escape(text) + r" Available: \url{" + url + "}.")
    lines.extend([r"\end{thebibliography}", r"\end{document}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_pdf(content: dict, path: Path) -> int:
    width, height = 8.5 * inch, 11 * inch
    margin, gap = 0.65 * inch, 0.25 * inch
    column = (width - 2 * margin - gap) / 2
    body = ParagraphStyle("Body", fontName="Times-Roman", fontSize=10, leading=12, spaceAfter=5, alignment=TA_JUSTIFY)
    heading = ParagraphStyle("Heading", parent=body, fontName="Times-Bold", fontSize=10, leading=12, spaceBefore=8, spaceAfter=6, alignment=TA_CENTER, keepWithNext=True)
    small = ParagraphStyle("Small", parent=body, fontSize=8, leading=9.5, alignment=TA_LEFT)
    cell = ParagraphStyle("Cell", parent=small, fontSize=7.4, leading=8.8, spaceAfter=0)
    doc = BaseDocTemplate(str(path), pagesize=(width, height), leftMargin=margin, rightMargin=margin,
                          topMargin=margin, bottomMargin=margin, title=content["title"], author=", ".join(content["authors"]))

    def draw_page(canvas, document):
        canvas.saveState()
        canvas.setFont("Times-Roman", 8)
        canvas.drawString(margin, 29, "COMP 263 | CropGuard AI | " + ("Draft" if content["draft"] else "Measured report preview"))
        canvas.drawRightString(width-margin, 29, str(document.page))
        if document.page == 1:
            title_style = ParagraphStyle("Title", fontName="Times-Roman", fontSize=17, leading=20, alignment=TA_CENTER)
            title = Paragraph(escape(content["title"]), title_style)
            tw, th = title.wrap(width-2*margin, 70)
            title.drawOn(canvas, margin, height-margin-th)
            canvas.setFont("Times-Roman", 10)
            canvas.drawCentredString(width/2, height-margin-th-18, ", ".join(AUTHORS[:2]))
            canvas.drawCentredString(width/2, height-margin-th-31, ", ".join(AUTHORS[2:]))
            canvas.setFont("Times-Roman", 9)
            canvas.drawCentredString(width/2, height-margin-th-46, "Centennial College, COMP 263")
            canvas.setFont("Times-Bold", 8)
            canvas.drawCentredString(width/2, height-margin-th-62, content["status"])
        canvas.restoreState()

    def frames(top):
        return [Frame(margin + index*(column+gap), margin, column, top-margin,
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
                      id=f"column{index}") for index in range(2)]

    doc.addPageTemplates([PageTemplate(id="first", frames=frames(height-margin-140), onPage=draw_page, autoNextPageTemplate="later"),
                          PageTemplate(id="later", frames=frames(height-margin), onPage=draw_page)])
    story = [Paragraph("<b>Abstract - </b>" + escape(content["abstract"]), body)]
    for section in content["sections"]:
        story.append(Paragraph(escape(section["title"]), heading))
        for paragraph in section["paragraphs"]:
            story.append(Paragraph(escape(paragraph), body))
        for table in section["tables"]:
            story.append(Paragraph(escape(table["caption"]), small))
            values = [[Paragraph("<b>" + escape(value) + "</b>", cell) for value in table["headers"]]]
            values.extend([[Paragraph(escape(str(value)), cell) for value in row] for row in table["rows"]])
            widths = [column*.31] + [column*.138]*5 if len(table["headers"]) == 6 else [column*.44, column*.28, column*.28]
            grid = Table(values, colWidths=widths, repeatRows=1, hAlign="LEFT")
            grid.setStyle(TableStyle([("LINEABOVE", (0,0), (-1,0), .6, colors.black),
                                      ("LINEBELOW", (0,0), (-1,0), .4, colors.black),
                                      ("LINEBELOW", (0,-1), (-1,-1), .6, colors.black),
                                      ("VALIGN", (0,0), (-1,-1), "TOP"),
                                      ("LEFTPADDING", (0,0), (-1,-1), 2), ("RIGHTPADDING", (0,0), (-1,-1), 2),
                                      ("TOPPADDING", (0,0), (-1,-1), 3), ("BOTTOMPADDING", (0,0), (-1,-1), 3)]))
            story.extend([grid, Spacer(1, 6)])
        for figure in section.get("figures", []):
            picture = Image(str(path.parent / figure["raster"]))
            picture.drawHeight = column * picture.imageHeight / picture.imageWidth
            picture.drawWidth = column
            story.append(KeepTogether([picture, Paragraph("Fig. 1. " + escape(figure["caption"]), small), Spacer(1, 6)]))
    story.append(Paragraph("References", heading))
    for i, (text, url) in enumerate(content["references"], 1):
        story.append(Paragraph(f'[{i}] {escape(text)} <link href="{escape(url)}" color="black"><u>Source</u></link>.', small))
    story.append(Paragraph("Format note: this PDF is an IEEE-style preview. The accompanying editable source uses the IEEEtran conference class [6]; compile and review that source for the official template layout.", small))
    doc.build(story)
    count = len(PdfReader(str(path)).pages)
    if count > 4:
        raise ValueError(f"Report exceeds the four-page limit: {count} pages. Shorten content before delivery.")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--status", choices=["auto", "draft", "measured"], default="auto")
    parser.add_argument("--tectonic", type=Path, help="Compile the official IEEEtran PDF with this Tectonic executable.")
    parser.add_argument("--plot-python", type=Path, default=Path(sys.executable), help="Python containing matplotlib for the measured learning-curve figure.")
    args = parser.parse_args()
    evidence = load_evidence(args.prepared.resolve(), args.results.resolve(), args.status)
    content = make_content(evidence)
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output.resolve()
    figure = add_measured_figure(content, evidence, args.results.resolve(), output, args.plot_python) if evidence["completed"] else None
    write_tex(content, output / "analysis_report.tex")
    pages = write_pdf(content, output / "analysis_report_preview.pdf")
    (output / "analysis_report_content.json").write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    sources = {}
    for folder, filenames in [(args.prepared, ["dataset_summary.json"]), (args.results, ["training_summary.json", "test_summary.json", "validation_comparison.csv", "provenance.json", "environment.json"])]:
        for name in filenames:
            path = folder / name
            if path.is_file():
                sources[audit_source_key(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if figure:
        for key in ("history_source", "training_source"):
            path = Path(figure[key])
            sources[audit_source_key(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    outputs = [str(output/name) for name in ["analysis_report_preview.pdf", "analysis_report.tex", "analysis_report_content.json"]]
    ieee_pages = compile_ieee(output / "analysis_report.tex", args.tectonic) if args.tectonic else None
    if ieee_pages is not None:
        outputs.insert(0, str(output / "analysis_report.pdf"))
    summary = {"status": content["status"], "measured_complete": evidence["completed"], "preview_pdf_pages": pages,
               "official_ieeetran_compiled": ieee_pages is not None, "official_pdf_pages": ieee_pages, "source_sha256": sources,
               "visual_review_required": True, "outputs": outputs}
    (output / "report_build.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def add_measured_figure(content: dict, evidence: dict, results: Path, output: Path, plot_python: Path) -> dict:
    """Use the validation-selected CNN history, never an invented learning curve."""
    name = next(name for name in evidence["train"]["finalists"] if name.startswith("cnn_"))
    history = results / name / "history.json"
    training_path = results / name / "training.json"
    training = read_json(training_path)
    if not history.is_file() or training.get("fingerprint") != evidence["train"]["fingerprint"]:
        raise ValueError("Selected-CNN history is missing or its training provenance differs.")
    prefix = output / "figures/cnn_learning_curves"
    result = subprocess.run([str(plot_python.resolve()), str(PROJECT / "scripts/report_plot.py"),
                             "--history", str(history), "--model", model_label(name), "--output", str(prefix)],
                            capture_output=True, text=True, timeout=120, check=False)
    if result.returncode:
        raise RuntimeError("Learning-curve plotting failed; choose --plot-python with matplotlib.\n" + result.stderr[-2000:])
    details = json.loads(result.stdout)
    if details["epochs"] != training["epochs_run"] or details["best_epoch"] != training["best_epoch"]:
        raise ValueError("History does not agree with the selected CNN training record.")
    figure = {"raster": "figures/cnn_learning_curves.png", "vector": "figures/cnn_learning_curves.pdf",
              "caption": f"Complete training and validation learning curves for {model_label(name)}, selected by validation macro-F1. The dashed line marks its lowest-validation-loss checkpoint (epoch {details['best_epoch']}). Training accuracy uses online augmentation; validation does not. Curves describe the recorded budget and do not prove convergence.",
              "history_source": str(history), "training_source": str(training_path), **details}
    section = next(section for section in content["sections"] if section["title"].startswith("IV."))
    section["figures"] = [figure]
    return figure


def compile_ieee(source: Path, executable: Path) -> int:
    """Compile the actual IEEEtran source and enforce the four-page limit."""
    result = subprocess.run([str(executable.resolve()), "--keep-logs", "--outdir", str(source.parent.resolve()), str(source.resolve())],
                            cwd=str(source.parent.resolve()), text=True, capture_output=True, timeout=240, check=False)
    (source.parent / "latex_compile.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError("IEEEtran compilation failed; inspect latex_compile.txt.\n" + result.stderr[-3000:])
    pdf = source.with_suffix(".pdf")
    if not pdf.is_file():
        raise RuntimeError("Compiler returned successfully without the expected PDF.")
    pages = len(PdfReader(str(pdf)).pages)
    if pages > 4:
        raise ValueError(f"Compiled IEEEtran report exceeds the four-page limit: {pages} pages.")
    return pages


if __name__ == "__main__":
    main()
