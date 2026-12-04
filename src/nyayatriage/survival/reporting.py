"""Survival curve visualization (SVG/HTML) and case-selection utilities."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nyayatriage.survival.config import DatasetSchemaConfig
from nyayatriage.survival.registry import ModelStatusCard

_CURVE_COLORS: tuple[str, ...] = ("#2563eb", "#16a34a", "#d97706", "#dc2626", "#7c3aed")


def select_representative_cases(
    test_df: pd.DataFrame,
    risk_scores: np.ndarray,
    schema: DatasetSchemaConfig,
    n_cases: int = 4,
) -> pd.DataFrame:
    """Select diverse representative cases from the test set for survival curve display.

    Works on both synthetic and DDL schemas by falling back to risk-score quantiles
    when synthetic-specific columns or case types are absent.
    """
    df = test_df.copy()
    df["_risk_score"] = risk_scores

    selected_indices: list[int] = []

    # Try to pick 1 censored case + 3 diverse risk-quantile cases
    censored = df[df[schema.event_column] == 0]
    if not censored.empty:
        selected_indices.append(int(censored.index[0]))

    disposed = df[df[schema.event_column] == 1].sort_values("_risk_score")
    if not disposed.empty:
        remaining = n_cases - len(selected_indices)
        quantiles = np.linspace(0.05, 0.95, max(remaining, 1))
        for q in quantiles:
            pos = min(int(round(q * (len(disposed) - 1))), len(disposed) - 1)
            idx = int(disposed.index[pos])
            if idx not in selected_indices:
                selected_indices.append(idx)

    # Fill any remaining slots if needed
    for idx in df.index:
        if len(selected_indices) >= n_cases:
            break
        if int(idx) not in selected_indices:
            selected_indices.append(int(idx))

    return df.loc[selected_indices[:n_cases]].drop(columns=["_risk_score"]).reset_index(drop=True)


def render_survival_curves_svg(
    times_grid: np.ndarray,
    surv_matrix: np.ndarray,
    case_labels: list[str],
    max_days: float | None = None,
) -> str:
    """Render an inline SVG plot of individual survival curves S(t | x)."""
    width, height = 820, 400
    pad_l, pad_r, pad_t, pad_b = 70, 30, 30, 55
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    t_max = float(max_days) if max_days is not None else float(np.max(times_grid))
    t_max = max(t_max, 1.0)

    def x_px(t: float) -> float:
        return pad_l + (min(max(t, 0.0), t_max) / t_max) * plot_w

    def y_px(s: float) -> float:
        return pad_t + (1.0 - min(max(s, 0.0), 1.0)) * plot_h

    lines: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;" xmlns="http://www.w3.org/2000/svg">',
        f'<text x="{pad_l}" y="20" font-family="system-ui,sans-serif" font-size="14" font-weight="600" fill="#0f172a">Predicted Individual Survival Curves S(t | x) — Cox PH</text>',
    ]

    # Horizontal gridlines & Y ticks
    for y_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        yp = y_px(y_val)
        dash = ' stroke-dasharray="4,4" stroke="#94a3b8"' if y_val == 0.5 else ' stroke="#e2e8f0"'
        lines.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}"{dash} stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="11" fill="#475569">{y_val:.2f}</text>')

    # Vertical gridlines & X ticks
    n_xticks = 5
    for i in range(n_xticks + 1):
        t_val = (t_max * i) / n_xticks
        xp = x_px(t_val)
        lines.append(f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{height - pad_b}" stroke="#f1f5f9" stroke-width="1"/>')
        lines.append(f'<text x="{xp:.1f}" y="{height - pad_b + 18}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="#475569">{int(round(t_val))}d</text>')

    # Axes
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#334155" stroke-width="1.5"/>')
    lines.append(f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#334155" stroke-width="1.5"/>')
    lines.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 12}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="12" fill="#334155">Time Since Filing (Days)</text>')
    lines.append(f'<text x="18" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})" font-family="system-ui,sans-serif" font-size="12" fill="#334155">Survival Probability S(t)</text>')

    # Downsample grid for clean SVG path size
    step = max(1, len(times_grid) // 180)
    grid_sub = times_grid[::step]
    surv_sub = surv_matrix[:, ::step]

    for idx in range(surv_sub.shape[0]):
        color = _CURVE_COLORS[idx % len(_CURVE_COLORS)]
        pts = [f"{x_px(0.0):.1f},{y_px(1.0):.1f}"]
        for t_val, s_val in zip(grid_sub, surv_sub[idx]):
            pts.append(f"{x_px(float(t_val)):.1f},{y_px(float(s_val)):.1f}")
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{" ".join(pts)}"/>')

    # Legend box inside top-right
    leg_x = width - pad_r - 290
    leg_y = pad_t + 10
    leg_h = 18 + 20 * len(case_labels)
    lines.append(f'<rect x="{leg_x}" y="{leg_y}" width="280" height="{leg_h}" rx="6" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>')
    for idx, label in enumerate(case_labels):
        color = _CURVE_COLORS[idx % len(_CURVE_COLORS)]
        cy = leg_y + 18 + idx * 20
        lines.append(f'<line x1="{leg_x + 10}" y1="{cy - 4}" x2="{leg_x + 28}" y2="{cy - 4}" stroke="{color}" stroke-width="2.5"/>')
        lines.append(f'<text x="{leg_x + 35}" y="{cy}" font-family="system-ui,sans-serif" font-size="11" fill="#0f172a">{html.escape(label)}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def _format_metric(val: float | None, fmt: str = ".4f") -> str:
    return "N/A" if val is None else format(val, fmt)


def generate_html_report(
    output_path: Path,
    cards: list[ModelStatusCard],
    svg_chart: str,
    case_summaries: pd.DataFrame,
    selected_cases_df: pd.DataFrame,
    schema: DatasetSchemaConfig,
    top_coefs: pd.DataFrame,
) -> Path:
    """Write a self-contained HTML report with model-status cards and survival curves."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    badge_text = "100% SYNTHETIC DATA" if schema.is_synthetic else f"DATASET: {schema.dataset_name}"
    badge_bg = "#fef3c7" if schema.is_synthetic else "#dbeafe"
    badge_fg = "#92400e" if schema.is_synthetic else "#1e40af"

    card_html_parts: list[str] = []
    for card in cards:
        if card.status == "trained":
            status_bg, status_fg, status_label = "#dcfce7", "#166534", "TRAINED"
            metrics = card.metrics or {}
            c_idx_str = _format_metric(metrics.get("c_index"))
            ibs_str = _format_metric(metrics.get("integrated_brier_score"))
            metrics_block = (
                f"<p><strong>C-index:</strong> {c_idx_str}</p>"
                f"<p><strong>IPCW IBS:</strong> {ibs_str}</p>"
                f"<p><strong>Eval Samples:</strong> {metrics.get('n_eval_samples', 'N/A')}</p>"
            )
        else:
            status_bg, status_fg, status_label = "#f1f5f9", "#475569", "NOT IMPLEMENTED"
            metrics_block = (
                "<p><strong>C-index:</strong> — (not evaluated)</p>"
                "<p><strong>IPCW IBS:</strong> — (not evaluated)</p>"
                "<p><strong>Eval Samples:</strong> —</p>"
            )

        card_html_parts.append(
            f"""
            <div class="card">
              <div class="card-header">
                <h3>{html.escape(card.model_name)}</h3>
                <span class="pill" style="background:{status_bg};color:{status_fg};">{status_label}</span>
              </div>
              <p class="family">{html.escape(card.family)}</p>
              <div class="metrics">{metrics_block}</div>
              <p class="notes">{html.escape(card.notes)}</p>
            </div>
            """
        )

    # Merge display context for selected cases
    merged = case_summaries.copy()
    for col in ("type_name", "judge_position", schema.duration_column, schema.event_column):
        if col in selected_cases_df.columns:
            merged[col] = selected_cases_df[col].values

    rows_html: list[str] = []
    horizon_cols = [c for c in merged.columns if c.startswith("surv_prob_")]
    for _, row in merged.iterrows():
        med_str = "Not reached" if pd.isna(row["median_survival_days"]) else f"{row['median_survival_days']:.0f}d"
        obs_str = f"{int(row[schema.duration_column])}d ({'Disposed' if int(row[schema.event_column]) == 1 else 'Pending/Censored'})"
        h_cells = "".join(f"<td>{row[hc]:.3f}</td>" for hc in horizon_cols)
        rows_html.append(
            f"<tr>"
            f"<td><code>{html.escape(str(row['case_id']))}</code></td>"
            f"<td>{html.escape(str(row.get('type_name', '—')))}</td>"
            f"<td>{obs_str}</td>"
            f"<td>{row['log_hazard_score']:.3f}</td>"
            f"<td>{row['hazard_ratio']:.3f}</td>"
            f"<td>{med_str}</td>"
            f"{h_cells}"
            f"</tr>"
        )

    horizon_headers = "".join(
        f"<th>S({hc.replace('surv_prob_', '')})</th>" for hc in horizon_cols
    )

    coef_rows = "".join(
        f"<tr><td><code>{html.escape(str(r['feature']))}</code></td>"
        f"<td>{r['coef']:.4f}</td><td>{r['hazard_ratio']:.4f}</td></tr>"
        for _, r in top_coefs.iterrows()
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>NyayaTriage Survival Analysis Report</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px auto; max-width: 1100px; color: #0f172a; background: #f8fafc; padding: 0 16px; }}
    .banner {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; background: {badge_bg}; color: {badge_fg}; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 16px; margin: 16px 0 28px; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
    .card-header {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
    .card-header h3 {{ margin: 0; font-size: 16px; }}
    .pill {{ font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 999px; }}
    .family {{ font-size: 12px; color: #64748b; margin: 6px 0 12px; }}
    .metrics p {{ margin: 4px 0; font-size: 13px; }}
    .notes {{ font-size: 12px; color: #475569; margin-top: 10px; border-top: 1px solid #f1f5f9; padding-top: 8px; }}
    table {{ width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; margin-top: 12px; font-size: 13px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #f1f5f9; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    h2 {{ margin-top: 28px; font-size: 18px; }}
  </style>
</head>
<body>
  <span class="banner">{html.escape(badge_text)}</span>
  <h1>NyayaTriage — Survival Analysis Module</h1>

  <h2>Model-Status Cards</h2>
  <div class="grid">
    {''.join(card_html_parts)}
  </div>

  <h2>Survival Curves for Selected Cases</h2>
  {svg_chart}

  <h2>Individual Case Survival Predictions</h2>
  <table>
    <thead>
      <tr>
        <th>Case ID</th>
        <th>Case Type</th>
        <th>Observed</th>
        <th>Log-Hazard</th>
        <th>Hazard Ratio</th>
        <th>Median Pred.</th>
        {horizon_headers}
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>

  <h2>Top Cox PH Covariate Effects</h2>
  <table>
    <thead>
      <tr><th>Feature</th><th>Coefficient (log-HR)</th><th>Hazard Ratio</th></tr>
    </thead>
    <tbody>
      {coef_rows}
    </tbody>
  </table>
</body>
</html>
"""
    output_path.write_text(doc, encoding="utf-8")
    return output_path
