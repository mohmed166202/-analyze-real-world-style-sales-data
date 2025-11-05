"""Markdown report generation for the Oil Sales pipeline."""

from __future__ import annotations

import os
from typing import Dict, Any, List
import csv

def _try_generate_pdf(report_md_text: str, pdf_path: str, image_paths: List[str]) -> None:
    """Best-effort PDF export using reportlab if available.

    Embeds text and attempts to place images sequentially. If reportlab is not
    installed, silently skip PDF generation.
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        from reportlab.lib.utils import ImageReader
        from reportlab.lib.units import cm
    except Exception:
        return

    import textwrap
    import os

    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4

    # Write text content (basic, ignoring Markdown formatting)
    y = height - 2 * cm
    for para in report_md_text.split("\n\n"):
        for line in textwrap.wrap(para, width=100):
            c.drawString(2 * cm, y, line)
            y -= 0.6 * cm
            if y < 2 * cm:
                c.showPage()
                y = height - 2 * cm
        y -= 0.6 * cm
        if y < 2 * cm:
            c.showPage()
            y = height - 2 * cm

    # Add images one per page height-wise
    for img in image_paths:
        try:
            ir = ImageReader(img)
        except Exception:
            continue
        c.showPage()
        img_w, img_h = ir.getSize()
        max_w = width - 4 * cm
        max_h = height - 4 * cm
        scale = min(max_w / img_w, max_h / img_h)
        draw_w, draw_h = img_w * scale, img_h * scale
        c.drawImage(ir, (width - draw_w) / 2, (height - draw_h) / 2, draw_w, draw_h)

    c.save()


def _format_metrics_table(metrics: Dict[str, Any]) -> str:
    lines = ["| Metric | Value |", "|---|---|"]
    for k, v in metrics.items():
        lines.append(f"| {k} | {v} |")
    return "\n".join(lines)


def _read_top_spikes(spikes_csv_path: str, top_n: int = 10) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not spikes_csv_path or not os.path.exists(spikes_csv_path):
        return rows
    try:
        with open(spikes_csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            data = list(reader)
        # sort by absolute pct_change descending
        data.sort(key=lambda r: abs(float(r.get("pct_change", 0) or 0)), reverse=True)
        rows = data[:top_n]
    except Exception:
        return []
    return rows


def generate_markdown_report(
    report_path: str,
    cleaning_summary_path: str,
    eda_outputs: Dict[str, str],
    eda_summary: Dict[str, Any],
    modeling_results: Dict[str, Any],
    insights: List[Dict[str, str]],
    plots_dir: str,
    spikes_csv_path: str | None = None,
) -> None:
    """Create Markdown report consolidating the pipeline results and a best-effort PDF."""
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    # Modeling metrics
    reg_section = ""
    reg = modeling_results.get("regression", {})
    if reg:
        reg_lines = ["### Regression Models", ""]
        for name, info in reg.get("models", {}).items():
            reg_lines.append(f"- {name}:")
            reg_lines.append("")
            reg_lines.append(_format_metrics_table(info.get("metrics", {})))
            reg_lines.append("")
        best = reg.get("best", {})
        if best.get("name"):
            reg_lines.append(
                f"**Best Regression**: {best['name']} (by {best['criterion']}: {best['score']})"
            )
        reg_section = "\n".join(reg_lines)

    cls_section = ""
    cls = modeling_results.get("classification", {})
    if cls:
        cls_lines = ["### Classification Models", ""]
        for name, info in cls.get("models", {}).items():
            cls_lines.append(f"- {name}:")
            cls_lines.append("")
            cls_lines.append(_format_metrics_table(info.get("metrics", {})))
            cls_lines.append("")
        best = cls.get("best", {})
        if best.get("name"):
            cls_lines.append(
                f"**Best Classification**: {best['name']} (by {best['criterion']}: {best['score']})"
            )
        cls_section = "\n".join(cls_lines)

    # EDA plots section
    eda_plot_lines = ["### EDA Plots", ""]
    for name, path in eda_outputs.items():
        rel = os.path.relpath(path, os.path.dirname(report_path))
        rel_posix = rel.replace("\\", "/")
        eda_plot_lines.append(f"- {name}: ![]({rel_posix})")
    eda_plots_section = "\n".join(eda_plot_lines)
    # Price spike summary note
    spike_note = "### Price Spike Summary\nIf available, see `price_spikes_summary.csv` for month-over-month average price spikes (|pct_change| ≥ 50%) at SKU/brand level.\n"
    # Build Top 10 table inline
    top_spikes = _read_top_spikes(spikes_csv_path or "")
    spike_table = ""
    if top_spikes:
        headers = list(top_spikes[0].keys())
        header_line = "| " + " | ".join(headers) + " |"
        sep_line = "|" + "---|" * len(headers)
        lines = [header_line, sep_line]
        for r in top_spikes:
            row_line = "| " + " | ".join(str(r.get(h, "")) for h in headers) + " |"
            lines.append(row_line)
        spike_table = "\n".join(lines)

    # Insights section
    insights_lines = ["### Business Insights", ""]
    for i, ins in enumerate(insights, 1):
        insights_lines.append(f"{i}. **Observation**: {ins['observation']}")
        insights_lines.append(f"   - Evidence: {ins['evidence']}")
        insights_lines.append(f"   - Recommended action: {ins['action']}")
    insights_section = "\n".join(insights_lines)

    # Header and content
    # Model selection rationale snippet
    reg_best = modeling_results.get("regression", {}).get("best", {})
    cls_best = modeling_results.get("classification", {}).get("best", {})
    model_rationale = []
    if reg_best.get("name"):
        model_rationale.append(f"Regression: selected {reg_best['name']} for lowest RMSE.")
    if cls_best.get("name"):
        model_rationale.append(f"Classification: selected {cls_best['name']} for highest F1.")
    rationale_text = " ".join(model_rationale) if model_rationale else "Selected models based on validation metrics."

    # Time-based evaluation section
    time_eval_section = ""
    tbev = modeling_results.get("time_based_eval")
    if tbev:
        hold = tbev.get("holdout_metrics", {})
        tscv = tbev.get("tscv_metrics", [])
        lines = ["### Time-based Evaluation", "", f"Holdout month: {tbev.get('holdout_month')}", "",
                 "Holdout (Regression):", _format_metrics_table(hold), ""]
        if tscv:
            lines.append("TimeSeriesSplit CV (Regression):")
            for i, m in enumerate(tscv, 1):
                lines.append(f"Fold {i}:")
                lines.append(_format_metrics_table(m))
                lines.append("")
        time_eval_section = "\n".join(lines)

    content = f"""
## Oil Sales Data Analysis and Prediction System

### Overview
This report summarizes data cleaning, EDA, modeling, and insights for the edible oils sales dataset (2022–2023).

### Data Cleaning Summary
CSV summary saved at: `{os.path.relpath(cleaning_summary_path, os.path.dirname(report_path))}`

Cleaning Strategy:
- Standardized categorical text (strip, lowercase)
- Numeric conversion for year/month/price/size/value/volume
- Fixed negatives -> NaN then imputed (numeric median, categorical mode)
- IQR-based outlier capping
- Dropped duplicates

{eda_plots_section}

{spike_note}
{spike_table}

### EDA Summary Metrics
{_format_metrics_table(eda_summary)}

{reg_section}

{cls_section}

{time_eval_section}

### Model Selection Rationale
{rationale_text}

{insights_section}

### Next Steps
- Consider time-series forecasting (Prophet, SARIMAX) for monthly demand.
- Explore price elasticity modeling per city/brand.
- Add store-level features and promotions for uplift modeling.
 
### Assumptions & Data Limitations
- All-missing columns are dropped; if business-critical (e.g., size/price bracket), enrich data upstream.
- Median threshold used for High/Low classification; different thresholds change class balance.
- IQR capping and non-negativity floors may attenuate extreme outliers.
- Time-based evaluation uses last month as holdout; seasonality beyond observed range is not guaranteed.
""".strip()

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content + "\n")

    # Best-effort PDF alongside Markdown
    pdf_path = os.path.splitext(report_path)[0] + ".pdf"
    image_paths = list(eda_outputs.values())
    _try_generate_pdf(content, pdf_path, image_paths)
    # Fallback HTML if PDF lib missing
    html_path = os.path.splitext(report_path)[0] + ".html"
    try:
        with open(html_path, "w", encoding="utf-8") as f:
            # naive markdown to html wrapper
            f.write("<pre>" + content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") + "</pre>")
    except Exception:
        pass


