"""Benchmarks and results, read only from real files in results/."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
ROOT = APP_DIR.parent
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from app import state  # noqa: E402
from app.components import layout, visuals  # noqa: E402
from app.services import results_service  # noqa: E402

state.init_state()
layout.page_header(
    "Benchmarks and results",
    "Every number here is read from a file in results/. Missing files are shown as NOT RUN; "
    "nothing is estimated.",
    step=7,
)
layout.disclaimer()


def _not_run(title: str, message: str, command: str | None = None) -> None:
    with st.container(border=True):
        st.subheader(f"{title} · NOT RUN", icon=":material/schedule:")
        st.write(message)
        if command:
            st.code(command, language="bash")


metrics = results_service.training_metrics()
history = results_service.history()
roc = results_service.roc()
edge = results_service.edge_benchmark()
cpp_parity = results_service.cpp_parity()
onnx_parity = results_service.onnx_parity()
blur = results_service.qc_blur()
survey = results_service.survey()

file_rows = [
    {
        "Result file": name,
        "Status": "present" if exists else "missing",
        "Path": str(path.relative_to(results_service.ROOT)),
    }
    for name, path, exists in results_service.available_files()
]
with st.expander("Result files", icon=":material/folder_open:"):
    st.dataframe(file_rows, hide_index=True, width="stretch")
    st.caption(
        "The Benchmarks page never computes metrics. Copy a new metrics JSON into results/ "
        "and keep its provenance label accurate."
    )

tabs = st.tabs(["Classifier (synthetic)", "Edge deployment", "QC and survey", "Real CAMELYON16"])

with tabs[0]:
    if metrics is None:
        _not_run(
            "Patch classifier metrics",
            "No classifier metrics JSON is present in results/.",
            "python -m wsipipe.train --config configs/train_smoke.yaml",
        )
    else:
        st.warning(
            "Synthetic smoke run. These metrics prove the training/evaluation code runs; they "
            "are not evidence of performance on real tissue.",
            title=f"Provenance: {metrics.get('provenance', 'unknown')}",
            icon=":material/warning:",
        )
        test = metrics.get("test", {})
        layout.metric_cards(
            [
                ("AUC", f"{test.get('auc', float('nan')):.4f}", "Synthetic test tiles"),
                ("F1", f"{test.get('f1', float('nan')):.4f}", "Synthetic test tiles"),
                (
                    "Precision",
                    f"{test.get('precision', float('nan')):.4f}",
                    "Synthetic test tiles",
                ),
                ("Recall", f"{test.get('recall', float('nan')):.4f}", "Synthetic test tiles"),
                ("Tiles tested", f"{int(test.get('n', 0)):,}", "Held-out synthetic slide ids"),
            ]
        )
        left, right = st.columns([1, 1.1], gap="large")
        with left:
            cm = test.get("confusion", {})
            matrix = [
                [int(cm.get("tn", 0)), int(cm.get("fp", 0))],
                [int(cm.get("fn", 0)), int(cm.get("tp", 0))],
            ]
            st.plotly_chart(
                visuals.confusion_matrix(matrix),
                width="stretch",
                theme="streamlit",
                alt="Confusion matrix on synthetic test tiles",
            )
        with right:
            if roc is not None and {"fpr", "tpr"}.issubset(roc.columns):
                st.plotly_chart(
                    visuals.roc_curve(roc, auc=test.get("auc")),
                    width="stretch",
                    theme="streamlit",
                    alt="ROC curve on synthetic test tiles",
                )
            else:
                st.caption("ROC points file missing; curve not plotted.")

        bootstrap = metrics.get("test_bootstrap_by_slide", {})
        if bootstrap:
            st.markdown("**Bootstrap confidence intervals over slides**")
            rows = []
            for name, values in bootstrap.items():
                if not isinstance(values, dict):
                    continue
                rows.append(
                    {
                        "Metric": name,
                        "Point": round(float(values.get("point", float("nan"))), 4),
                        "Mean": round(float(values.get("mean", float("nan"))), 4),
                        "95% CI low": round(float(values.get("ci_low", float("nan"))), 4),
                        "95% CI high": round(float(values.get("ci_high", float("nan"))), 4),
                    }
                )
            st.dataframe(rows, hide_index=True, width="stretch")
            st.caption(
                "The synthetic test split has two slides, so the resampled intervals are "
                "degenerate. Real CAMELYON16 metrics would need a larger slide-level test set."
            )

        if history is not None:
            st.markdown("**Training history (real run)**")
            loss = visuals.multi_line(
                history,
                x="epoch",
                y_columns={"train_loss": "train loss", "val_loss": "validation loss"},
                title="Synthetic smoke run · loss",
                xlabel="Epoch",
                ylabel="Cross-entropy loss",
            )
            st.plotly_chart(loss, width="stretch", theme="streamlit", alt="Training loss curves")
            auc_fig = visuals.line(
                history,
                x="epoch",
                y="val_auc",
                title="Synthetic smoke run · validation AUC",
                xlabel="Epoch",
                ylabel="AUC",
            )
            auc_fig.update_yaxes(range=[0, 1.02])
            st.plotly_chart(
                auc_fig, width="stretch", theme="streamlit", alt="Validation AUC by epoch"
            )
        else:
            st.caption("Training history CSV missing.")
        if results_service.TRAINING_CURVES.exists():
            with st.expander("Saved training-curve image", icon=":material/image:"):
                st.image(
                    results_service.TRAINING_CURVES,
                    caption="weights/smoke/training_curves.png (synthetic run)",
                    width="stretch",
                    alt="Training curves from the synthetic smoke run",
                )

with tabs[1]:
    if edge is None:
        _not_run(
            "Edge benchmark",
            "No edge benchmark JSON is present in results/.",
            "python scripts/export_onnx.py --weights weights/smoke/best.pt --out weights/model_fp32.onnx",
        )
    else:
        st.caption(
            f"Provenance: {edge.get('provenance', 'unknown')} · "
            f"synthetic data: {edge.get('synthetic_data')} · "
            f"{edge.get('note', '')}"
        )
        rows = []
        for runtime, key in [
            ("Python ORT", "python_fp32"),
            ("Python ORT", "python_int8"),
            ("C++ ORT", "cpp_fp32"),
            ("C++ ORT", "cpp_int8"),
        ]:
            block = edge.get(key, {})
            if not block:
                continue
            rows.append(
                {
                    "Runtime": runtime,
                    "Build": key.split("_")[-1].upper(),
                    "Latency mean (ms)": round(
                        float(block.get("latency_ms_mean", float("nan"))), 2
                    ),
                    "p95 (ms)": round(float(block.get("latency_ms_p95", float("nan"))), 2),
                    "Throughput (tiles/s)": round(
                        float(block.get("throughput_tiles_per_s", float("nan"))), 1
                    ),
                    "AUC": round(float(block.get("auc", float("nan"))), 4),
                    "F1": round(float(block.get("f1", float("nan"))), 4),
                    "Tiles": int(block.get("n", 0)),
                }
            )
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            "Accuracy is 1.0 because the synthetic test task is trivial. Latency and throughput "
            "are the meaningful measurements here. Python ran on Windows; C++ ran in WSL2 Ubuntu."
        )
        delta = edge.get("delta", {})
        if isinstance(delta, dict) and delta:
            layout.metric_cards(
                [
                    (
                        "AUC change (INT8 − FP32)",
                        f"{float(delta.get('auc', 0.0)):+.4f}",
                        "Synthetic test tiles",
                    ),
                    (
                        "F1 change (INT8 − FP32)",
                        f"{float(delta.get('f1', 0.0)):+.4f}",
                        "Synthetic test tiles",
                    ),
                    (
                        "Latency speed-up",
                        f"{float(delta.get('speedup_mean_latency', 0.0)):.2f}×",
                        "Python ORT FP32 / INT8",
                    ),
                ]
            )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**ONNX export parity (PyTorch vs ONNX)**")
            if onnx_parity:
                st.metric(
                    "Max abs diff",
                    f"{float(onnx_parity.get('max_abs_diff', float('nan'))):.2e}",
                    help=f"{onnx_parity.get('n_inputs', '?')} inputs; threshold 1e-4",
                )
                st.caption(f"Passed 1e-4: {onnx_parity.get('passed_1e-4')}")
            else:
                st.caption("Parity file missing.")
        with c2:
            st.markdown("**C++ vs Python ONNX parity**")
            if cpp_parity:
                fp32 = cpp_parity.get("cpp_vs_python_fp32", {})
                int8 = cpp_parity.get("cpp_vs_python_int8", {})
                st.metric(
                    "FP32 max abs diff", f"{float(fp32.get('max_abs_diff', float('nan'))):.2e}"
                )
                st.metric(
                    "INT8 max abs diff", f"{float(int8.get('max_abs_diff', float('nan'))):.2e}"
                )
                st.caption(f"Tiles compared: {cpp_parity.get('n_tiles', '?')}")
            else:
                st.caption("C++ parity file missing.")

        sizes = []
        for spec_key, path in [
            ("FP32", results_service.ROOT / "weights/model_fp32.onnx"),
            ("INT8", results_service.ROOT / "weights/model_int8.onnx"),
        ]:
            if path.exists():
                sizes.append({"Model": spec_key, "Size (MB)": round(path.stat().st_size / 1e6, 1)})
        if sizes:
            st.dataframe(sizes, hide_index=True, width="stretch")

with tabs[2]:
    if survey is None:
        _not_run(
            "Slide survey",
            "No survey CSV is present in results/.",
            "python scripts/survey_slides.py --out outputs/survey",
        )
    else:
        st.markdown("**Tissue detection and QC on public sample slides**")
        st.dataframe(survey, hide_index=True, width="stretch")
        st.caption(
            "Six readable public slides; tile sampling capped at 300 per slide. "
            "The JP2K slide exposes a real threshold-transfer failure."
        )
    if blur is None:
        _not_run(
            "QC blur sensitivity",
            "No blur summary JSON is present in results/.",
            "python scripts/qc_blur_experiment.py --out outputs/figures",
        )
    else:
        st.markdown("**Focus metrics vs synthetic Gaussian blur (real tiles)**")
        rows = []
        curves: dict[str, pd.Series] = {}
        for metric, values in blur.items():
            if not isinstance(values, dict) or "mean_spearman_vs_sigma" not in values:
                continue
            rows.append(
                {
                    "Metric": metric,
                    "Mean Spearman vs sigma": round(float(values["mean_spearman_vs_sigma"]), 4),
                    "Tiles": int(values.get("n_tiles", 0)),
                }
            )
            curves[metric] = pd.Series(values.get("normalized_values", {}), dtype=float)
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")
        if curves:
            frame = pd.DataFrame(curves)
            frame.index = frame.index.astype(float)
            frame = frame.sort_index().reset_index().rename(columns={"index": "sigma"})
            fig = visuals.multi_line(
                frame,
                x="sigma",
                y_columns={column: column for column in curves},
                title="Normalized focus metrics vs blur",
                xlabel="Gaussian sigma (px)",
                ylabel="Metric relative to sharp (a.u.)",
            )
            fig.update_yaxes(type="log")
            st.plotly_chart(
                fig, width="stretch", theme="streamlit", alt="Focus metrics versus blur"
            )
        st.caption("QC accuracy against hand labels is NOT RUN: no hand-labelled tile set exists.")

with tabs[3]:
    camelyon = results_service.read_json(results_service.RESULTS / "camelyon16_metrics.json")
    if camelyon is None:
        _not_run(
            "Real CAMELYON16 model",
            "No real CAMELYON16 metrics file is present in results/. The local 12-slide run "
            "writes results/camelyon16_metrics.json; restore it or re-run the training notebook.",
        )
        st.code(
            "python scripts/extract_camelyon_labels.py "
            "--training-dir data/raw/camelyon16/training "
            "--out data/processed/camelyon16 --max-tiles-per-slide 2000\n"
            "python -m wsipipe.train --config configs/train_camelyon.yaml",
            language="bash",
        )
        st.caption(
            "Then copy weights/camelyon16/metrics.json into results/camelyon16_metrics.json. "
            "This page will render it without modification."
        )
    else:
        test = camelyon.get("test", {})
        st.warning(
            "Real-data results. Confirm the dataset version, split seed and provenance before "
            "quoting these numbers.",
            title=f"Provenance: {camelyon.get('provenance', 'unknown')}",
            icon=":material/database:",
        )
        evaluation = camelyon.get("evaluation", {})
        if evaluation:
            st.caption(
                f"Evaluation: {evaluation.get('tta_views', 1)} TTA view(s); "
                f"threshold {float(evaluation.get('threshold', 0.5)):.3f} selected on "
                f"{evaluation.get('threshold_selected_on', 'validation')}."
            )
        layout.metric_cards(
            [
                ("AUC", f"{test.get('auc', float('nan')):.4f}", "Slide-held-out"),
                ("F1", f"{test.get('f1', float('nan')):.4f}", "Slide-held-out"),
                ("Precision", f"{test.get('precision', float('nan')):.4f}", ""),
                ("Recall", f"{test.get('recall', float('nan')):.4f}", ""),
                ("Tiles tested", f"{int(test.get('n', 0)):,}", ""),
            ]
        )
        cm = test.get("confusion", {})
        st.plotly_chart(
            visuals.confusion_matrix(
                [
                    [int(cm.get("tn", 0)), int(cm.get("fp", 0))],
                    [int(cm.get("fn", 0)), int(cm.get("tp", 0))],
                ]
            ),
            width="stretch",
            theme="streamlit",
            alt="Confusion matrix on real CAMELYON16 test slides",
        )
        slide_metrics = results_service.read_json(
            results_service.RESULTS / "camelyon16_slide_metrics.json"
        )
        if slide_metrics:
            st.markdown("**Slide-level aggregation (mean of tile probabilities)**")
            block = slide_metrics.get("mean_score", {})
            layout.metric_cards(
                [
                    ("Slide AUC", f"{block.get('auc', float('nan')):.4f}", "Mean tile score"),
                    ("Slide F1", f"{block.get('f1', float('nan')):.4f}", "Mean tile score"),
                    (
                        "Slide recall",
                        f"{block.get('recall', float('nan')):.4f}",
                        "Mean tile score",
                    ),
                    (
                        "Slide count",
                        str(slide_metrics.get("slides", "?")),
                        "Held-out slides",
                    ),
                ]
            )
            boot = slide_metrics.get("bootstrap_mean_score", {})
            if boot:
                st.dataframe(
                    [
                        {
                            "Metric": key,
                            "Point": round(float(value.get("point", float("nan"))), 4),
                            "CI low": round(float(value.get("ci_low", float("nan"))), 4),
                            "CI high": round(float(value.get("ci_high", float("nan"))), 4),
                        }
                        for key, value in boot.items()
                        if isinstance(value, dict)
                    ],
                    hide_index=True,
                    width="stretch",
                )
            st.caption(
                "Slide-level intervals resample held-out slides. A small test set gives wide "
                "intervals; do not over-interpret them."
            )
        history_path = results_service.RESULTS / "camelyon16_history.csv"
        roc_path = results_service.RESULTS / "camelyon16_roc.csv"
        if history_path.exists():
            history = pd.read_csv(history_path)
            fig = visuals.multi_line(
                history,
                x="epoch",
                y_columns={"train_loss": "train loss", "val_loss": "validation loss"},
                title="CAMELYON16 training loss",
                xlabel="Epoch",
                ylabel="Cross-entropy loss",
            )
            st.plotly_chart(
                fig, width="stretch", theme="streamlit", alt="Real CAMELYON16 training loss"
            )
            auc_fig = visuals.line(
                history,
                x="epoch",
                y="val_auc",
                title="CAMELYON16 validation AUC",
                xlabel="Epoch",
                ylabel="AUC",
            )
            auc_fig.update_yaxes(range=[0, 1.02])
            st.plotly_chart(
                auc_fig,
                width="stretch",
                theme="streamlit",
                alt="Real CAMELYON16 validation AUC",
            )
        if roc_path.exists():
            roc = pd.read_csv(roc_path)
            st.plotly_chart(
                visuals.roc_curve(roc, auc=test.get("auc")),
                width="stretch",
                theme="streamlit",
                alt="Real CAMELYON16 held-out ROC",
            )
