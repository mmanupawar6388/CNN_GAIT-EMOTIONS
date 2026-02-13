"""
Report Generator
================
Generates a research-style PDF/HTML report with training curves,
confusion matrix, model comparison table, and system details.
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from utils.helpers import get_system_info


def generate_report(output_dir: str = None):
    """Generate a comprehensive HTML report of the project."""

    if output_dir is None:
        output_dir = os.path.join(config.BASE_DIR, "reports")
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 55)
    print("  📄 Generating Project Report")
    print("=" * 55)

    # ── Collect data ──
    history_path = os.path.join(config.MODEL_DIR, "training_history.json")
    eval_path = os.path.join(config.MODEL_DIR, "evaluation_results.json")
    comparison_path = os.path.join(config.MODEL_DIR, "comparison_results.json")

    history = None
    eval_results = None
    comparison = None

    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)
        print("  ✓ Training history loaded")

    if os.path.exists(eval_path):
        with open(eval_path) as f:
            eval_results = json.load(f)
        print("  ✓ Evaluation results loaded")

    if os.path.exists(comparison_path):
        with open(comparison_path) as f:
            comparison = json.load(f)
        print("  ✓ Comparison results loaded")

    # ── Generate plots ──
    plots = []

    # Training curves
    if history:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.patch.set_facecolor("#0a0a1a")
        for ax in [ax1, ax2]:
            ax.set_facecolor("#111128")
            ax.tick_params(colors="#9495b7")
            ax.xaxis.label.set_color("#9495b7")
            ax.yaxis.label.set_color("#9495b7")
            ax.title.set_color("#e8e8f0")
            for spine in ax.spines.values():
                spine.set_color("#2a2a4a")

        ax1.plot(history["train_loss"], label="Train", color="#667eea", linewidth=2)
        ax1.plot(history["val_loss"], label="Val", color="#f093fb", linewidth=2)
        ax1.set_title("Training & Validation Loss", fontsize=13, fontweight="bold")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend(facecolor="#111128", edgecolor="#2a2a4a", labelcolor="#e8e8f0")
        ax1.grid(True, alpha=0.15, color="#ffffff")

        ax2.plot(history["train_acc"], label="Train", color="#667eea", linewidth=2)
        ax2.plot(history["val_acc"], label="Val", color="#f093fb", linewidth=2)
        ax2.set_title("Training & Validation Accuracy", fontsize=13, fontweight="bold")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.legend(facecolor="#111128", edgecolor="#2a2a4a", labelcolor="#e8e8f0")
        ax2.grid(True, alpha=0.15, color="#ffffff")

        plt.tight_layout()
        curves_path = os.path.join(output_dir, "training_curves.png")
        plt.savefig(curves_path, dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
        plt.close()
        plots.append(("Training Curves", "training_curves.png"))
        print("  ✓ Training curves generated")

    # Confusion matrix
    if eval_results and "confusion_matrix" in eval_results:
        cm = np.array(eval_results["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(8, 6))
        fig.patch.set_facecolor("#0a0a1a")
        ax.set_facecolor("#111128")
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="RdPu",
            xticklabels=config.EMOTION_CLASSES,
            yticklabels=config.EMOTION_CLASSES,
            ax=ax, linewidths=0.5, linecolor="#2a2a4a",
            annot_kws={"color": "#e8e8f0", "fontsize": 14},
        )
        ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold", color="#e8e8f0")
        ax.set_xlabel("Predicted", fontsize=12, color="#9495b7")
        ax.set_ylabel("Actual", fontsize=12, color="#9495b7")
        ax.tick_params(colors="#9495b7")
        plt.tight_layout()
        cm_path = os.path.join(output_dir, "confusion_matrix.png")
        plt.savefig(cm_path, dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
        plt.close()
        plots.append(("Confusion Matrix", "confusion_matrix.png"))
        print("  ✓ Confusion matrix generated")

    # ── Generate HTML report ──
    sys_info = get_system_info()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Build comparison table HTML
    comparison_html = ""
    if comparison:
        rows = ""
        for name, r in comparison.items():
            rows += f"""
            <tr>
                <td><code>{name}</code></td>
                <td>{r.get('description','')}</td>
                <td>{r.get('parameters',0):,}</td>
                <td>{r.get('train_time_s',0):.1f}s</td>
                <td>{r.get('best_val_acc',0):.2%}</td>
                <td><strong>{r.get('test_accuracy',0):.2%}</strong></td>
            </tr>"""
        comparison_html = f"""
        <section>
            <h2>📊 Model Comparison</h2>
            <table>
                <thead>
                    <tr>
                        <th>Model</th><th>Description</th><th>Params</th>
                        <th>Train Time</th><th>Val Acc</th><th>Test Acc</th>
                    </tr>
                </thead>
                <tbody>{rows}</tbody>
            </table>
        </section>"""

    # Build eval metrics HTML
    eval_html = ""
    if eval_results:
        eval_html = f"""
        <section>
            <h2>🎯 Test Set Performance</h2>
            <p>Overall Accuracy: <strong>{eval_results.get('accuracy',0):.2%}</strong></p>
        </section>"""

    # Build plots HTML
    plots_html = ""
    for title, fname in plots:
        plots_html += f"""
        <section>
            <h2>{title}</h2>
            <img src="{fname}" alt="{title}" style="max-width:100%;border-radius:12px;border:1px solid #2a2a4a;">
        </section>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Gait Emotion AI — Project Report</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Inter', -apple-system, sans-serif;
            background: #0a0a1a; color: #e8e8f0;
            max-width: 900px; margin: 0 auto; padding: 40px 24px;
            line-height: 1.7;
        }}
        h1 {{
            font-size: 2rem; font-weight: 800; margin-bottom: 8px;
            background: linear-gradient(135deg, #667eea, #f093fb);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }}
        h2 {{ font-size: 1.2rem; margin: 32px 0 16px; color: #e8e8f0; }}
        p {{ color: #9495b7; margin-bottom: 12px; }}
        code {{ background: #1a1a3a; padding: 2px 8px; border-radius: 4px; font-size: 0.85em; color: #667eea; }}
        table {{
            width: 100%; border-collapse: collapse; margin: 16px 0;
            background: rgba(17,17,40,0.85); border-radius: 12px;
            overflow: hidden; border: 1px solid #2a2a4a;
        }}
        th {{ background: #1a1a3a; padding: 12px 16px; text-align: left;
             font-size: 0.8rem; text-transform: uppercase; color: #9495b7;
             letter-spacing: 0.05em; }}
        td {{ padding: 10px 16px; border-top: 1px solid #1a1a3a; font-size: 0.85rem; }}
        tr:hover td {{ background: rgba(102,126,234,0.05); }}
        section {{ margin-bottom: 32px; }}
        .meta {{ font-size: 0.8rem; color: #5c5d7e; margin-bottom: 24px; }}
        .badge {{
            display: inline-block; padding: 4px 12px; border-radius: 100px;
            font-size: 0.72rem; font-weight: 600; margin-right: 8px;
        }}
        .badge-blue {{ background: rgba(102,126,234,0.15); color: #667eea; }}
        .badge-pink {{ background: rgba(240,147,251,0.15); color: #f093fb; }}
        img {{ margin: 16px 0; }}
    </style>
</head>
<body>
    <h1>🧠 Gait Emotion AI — Report</h1>
    <p class="meta">Generated: {timestamp}</p>

    <section>
        <h2>⚙️ System Info</h2>
        <span class="badge badge-blue">PyTorch {sys_info['torch_version']}</span>
        <span class="badge badge-pink">{'CUDA: ' + sys_info['cuda_device'] if sys_info['cuda_available'] else 'CPU only'}</span>
        <p style="margin-top:12px;">Python: {sys_info['python_version'].split()[0]}</p>
    </section>

    <section>
        <h2>🏗️ Architecture</h2>
        <table>
            <tr><td>Emotion Classes</td><td>{', '.join(config.EMOTION_CLASSES)}</td></tr>
            <tr><td>Sequence Length</td><td>{config.SEQUENCE_LENGTH} frames</td></tr>
            <tr><td>Frame Size</td><td>{config.FRAME_WIDTH}×{config.FRAME_HEIGHT}</td></tr>
            <tr><td>CNN Filters</td><td>{config.CNN_FILTERS}</td></tr>
            <tr><td>LSTM Hidden</td><td>{config.LSTM_HIDDEN_SIZE}</td></tr>
            <tr><td>LSTM Layers</td><td>{config.LSTM_NUM_LAYERS}</td></tr>
        </table>
    </section>

    {comparison_html}
    {eval_html}
    {plots_html}

    <section>
        <h2>📌 Files</h2>
        <table>
            <tr><td>Model Checkpoint</td><td><code>{config.MODEL_CHECKPOINT}</code></td></tr>
            <tr><td>Training History</td><td><code>{history_path}</code></td></tr>
            <tr><td>Evaluation Results</td><td><code>{eval_path}</code></td></tr>
        </table>
    </section>
</body>
</html>"""

    report_path = os.path.join(output_dir, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n  ✅ Report saved to: {report_path}")
    print(f"  Open in browser: file:///{report_path.replace(os.sep, '/')}")
    return report_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate project report")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    args = parser.parse_args()
    generate_report(args.output)
