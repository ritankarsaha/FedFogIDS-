"""HTML report generator embedding all plots and metrics tables."""

import base64
import json
import logging
import os

logger = logging.getLogger(__name__)

_CSS = """
body { font-family: 'DejaVu Sans', Arial, sans-serif; background: #fff; color: #222;
       max-width: 1100px; margin: 0 auto; padding: 20px; }
h1 { color: #1a3a5c; border-bottom: 2px solid #1a3a5c; padding-bottom: 8px; }
h2 { color: #2c5f8a; margin-top: 32px; }
h3 { color: #3a7ab8; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; }
th { background: #2c5f8a; color: white; padding: 8px 12px; text-align: left; }
td { padding: 6px 12px; border: 1px solid #ccc; }
tr:nth-child(even) { background: #f5f8fc; }
pre { background: #f4f4f4; border: 1px solid #ddd; padding: 12px; border-radius: 4px;
      overflow-x: auto; font-size: 12px; }
.hash { font-family: monospace; font-size: 11px; color: #555; }
.metric-good { color: #1a7a1a; font-weight: bold; }
img { max-width: 100%; margin: 12px 0; border: 1px solid #ddd; border-radius: 4px; }
.section { margin: 24px 0; }
"""


def _embed_image(path: str) -> str:
    """Return an HTML <img> tag with base64-encoded PNG data URI."""
    if not os.path.exists(path):
        return f"<p><em>Plot not found: {path}</em></p>"
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="{os.path.basename(path)}">'


def _dict_table(d: dict, title: str = "") -> str:
    """Render a flat dict as an HTML table."""
    rows = ""
    for k, v in d.items():
        if isinstance(v, float):
            v_str = f"{v:.6f}"
        elif isinstance(v, list):
            v_str = ", ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in v)
        else:
            v_str = str(v)
        rows += f"<tr><td><b>{k}</b></td><td>{v_str}</td></tr>"
    header = f"<h3>{title}</h3>" if title else ""
    return f"{header}<table><tr><th>Metric</th><th>Value</th></tr>{rows}</table>"


def generate_report(
    run_config: dict,
    round_history: list[dict],
    final_metrics: dict,
    privacy_sweep: list[dict] | None,
    ablation: dict | None,
    plot_dir: str,
    output_path: str,
) -> None:
    """Generate a self-contained HTML report at output_path."""
    sections = []

    # Header
    sections.append(f"<h1>FedFogIDS — Federated Intrusion Detection System Report</h1>")

    # Config section
    sections.append('<div class="section">')
    sections.append("<h2>Run Configuration</h2>")
    sections.append(f"<pre>{json.dumps(run_config, indent=2, default=str)}</pre>")
    sections.append("</div>")

    # Final metrics
    sections.append('<div class="section">')
    sections.append("<h2>Final Global Metrics</h2>")
    sections.append(_dict_table(final_metrics, "Global Test Set Performance"))
    sections.append("</div>")

    # Convergence plot
    sections.append('<div class="section">')
    sections.append("<h2>Training Convergence</h2>")
    sections.append(_embed_image(os.path.join(plot_dir, "convergence_curve.png")))
    sections.append("</div>")

    # Round-by-round table
    sections.append('<div class="section">')
    sections.append("<h2>Round History</h2>")
    sections.append("<table><tr><th>Round</th><th>F1-macro</th><th>AUC</th>"
                    "<th>Accuracy</th><th>ε total</th><th>Block latency (ms)</th>"
                    "<th>Block hash (prefix)</th></tr>")
    for r in round_history:
        gm = r.get("global_metrics", {})
        sections.append(
            f"<tr><td>{r['round']}</td>"
            f"<td>{gm.get('f1_macro', 0):.4f}</td>"
            f"<td>{gm.get('auc_ovr', 0):.4f}</td>"
            f"<td>{gm.get('accuracy', 0):.4f}</td>"
            f"<td>{r.get('epsilon_total', 0):.4f}</td>"
            f"<td>{r.get('block_latency_ms', 0):.2f}</td>"
            f"<td class='hash'>{r.get('block_hash', '')[:16]}...</td></tr>"
        )
    sections.append("</table>")
    sections.append("</div>")

    # Confusion matrix and ROC
    for plot_name in ["confusion_matrix_global.png", "roc_curves_global.png"]:
        path = os.path.join(plot_dir, plot_name)
        if os.path.exists(path):
            sections.append('<div class="section">')
            sections.append(f"<h2>{plot_name.replace('_', ' ').replace('.png', '').title()}</h2>")
            sections.append(_embed_image(path))
            sections.append("</div>")

    # Blockchain latency plot
    sections.append('<div class="section">')
    sections.append("<h2>Blockchain Block Latency</h2>")
    sections.append(_embed_image(os.path.join(plot_dir, "blockchain_latency.png")))
    sections.append("</div>")

    # Resource usage
    sections.append('<div class="section">')
    sections.append("<h2>Simulated Resource Usage</h2>")
    sections.append(_embed_image(os.path.join(plot_dir, "resource_usage.png")))
    sections.append("</div>")

    # Privacy sweep
    if privacy_sweep:
        sections.append('<div class="section">')
        sections.append("<h2>Privacy–Utility Sweep</h2>")
        sections.append(_embed_image(os.path.join(plot_dir, "privacy_utility_tradeoff.png")))
        sections.append("<table><tr><th>ε</th><th>σ</th><th>F1-macro</th>"
                        "<th>AUC</th><th>MCC</th><th>Rounds</th></tr>")
        for r in privacy_sweep:
            eps_str = "∞" if r["epsilon"] == float("inf") else f"{r['epsilon']:.2f}"
            sections.append(
                f"<tr><td>{eps_str}</td><td>{r.get('sigma', 0):.4f}</td>"
                f"<td>{r.get('f1_macro', 0):.4f}</td>"
                f"<td>{r.get('auc_ovr', 0):.4f}</td>"
                f"<td>{r.get('mcc', 0):.4f}</td>"
                f"<td>{r.get('total_rounds', 0)}</td></tr>"
            )
        sections.append("</table></div>")

    # Ablation
    if ablation:
        sections.append('<div class="section">')
        sections.append("<h2>Ablation Study</h2>")
        sections.append(_embed_image(os.path.join(plot_dir, "ablation_comparison.png")))
        sections.append("<table><tr><th>Config</th><th>F1-macro</th><th>AUC</th>"
                        "<th>MCC</th><th>Accuracy</th></tr>")
        for cfg_name, metrics in ablation.items():
            sections.append(
                f"<tr><td>{cfg_name}</td>"
                f"<td>{metrics.get('f1_macro', 0):.4f}</td>"
                f"<td>{metrics.get('auc_ovr', 0):.4f}</td>"
                f"<td>{metrics.get('mcc', 0):.4f}</td>"
                f"<td>{metrics.get('accuracy', 0):.4f}</td></tr>"
            )
        sections.append("</table></div>")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>FedFogIDS Report</title>
<style>{_CSS}</style>
</head>
<body>
{"".join(sections)}
</body>
</html>"""

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    logger.info("HTML report written to %s", output_path)
