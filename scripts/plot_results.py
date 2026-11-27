"""
Murmur Visualization Engine
Generates publication-grade figures:
1. results/charts/error_rates.png: False-Stop Rate & Missed-Stop Rate with 95% Wilson CIs.
2. results/charts/latency_tradeoff.png: False-Stop vs Stop Delay Pareto trade-off curve.
"""

import os
import tempfile
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

RESULTS_PATH = Path("results/benchmark_results.json")
CHARTS_DIR = Path("results/charts")

def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)["test_results"]

    policies = ["P1_VAD", "P2_MinWords", "P3_BackchannelGate"]
    labels = ["P1: VAD-Only\n(200ms)", "P2: Min-Words\n(>=2 words)", "P3: BackchannelGate\n(Proposed)"]

    fs_rates = [data[p]["false_stop"]["rate"] * 100 for p in policies]
    fs_err_low = [max(0.0, fs_rates[i] - data[p]["false_stop"]["ci_lower"] * 100) for i, p in enumerate(policies)]
    fs_err_high = [max(0.0, data[p]["false_stop"]["ci_upper"] * 100 - fs_rates[i]) for i, p in enumerate(policies)]

    ms_rates = [data[p]["missed_stop"]["rate"] * 100 for p in policies]
    ms_err_low = [max(0.0, ms_rates[i] - data[p]["missed_stop"]["ci_lower"] * 100) for i, p in enumerate(policies)]
    ms_err_high = [max(0.0, data[p]["missed_stop"]["ci_upper"] * 100 - ms_rates[i]) for i, p in enumerate(policies)]

    delays = [data[p]["stop_delay_ms"]["median"] for p in policies]
    delay_err_low = [max(0.0, delays[i] - data[p]["stop_delay_ms"]["median_ci"][0]) for i, p in enumerate(policies)]
    delay_err_high = [max(0.0, data[p]["stop_delay_ms"]["median_ci"][1] - delays[i]) for i, p in enumerate(policies)]

    # -------------------------------------------------------------
    # Chart 1: Error Rates with Wilson 95% Confidence Intervals
    # -------------------------------------------------------------
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    x = np.arange(len(policies))
    width = 0.35

    rects1 = ax.bar(
        x - width/2, fs_rates, width,
        yerr=[fs_err_low, fs_err_high], capsize=5,
        label="False-Stop Rate (%) [Lower is Better]",
        color="#e74c3c", alpha=0.9, edgecolor="black", linewidth=1.2
    )
    rects2 = ax.bar(
        x + width/2, ms_rates, width,
        yerr=[ms_err_low, ms_err_high], capsize=5,
        label="Missed-Stop Rate (%) [Lower is Better]",
        color="#3498db", alpha=0.9, edgecolor="black", linewidth=1.2
    )

    ax.set_ylabel("Error Rate (%)", fontsize=12, fontweight="bold")
    ax.set_title("Turn-Taking Error Rates by Policy (with Wilson 95% CI)\nTest Set (n=224 trials, Speakers 4-10)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight="medium")
    ax.set_ylim(-2, 105)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)

    for rect in rects1:
        height = rect.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 6), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight="bold")

    for rect in rects2:
        height = rect.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 6), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight="bold")

    fig.tight_layout()
    chart1_path = CHARTS_DIR / "error_rates.png"
    plt.savefig(chart1_path)
    plt.close()
    print(f"📊 Saved Chart 1 to {chart1_path}")

    # -------------------------------------------------------------
    # Chart 2: Pareto Trade-Off: False-Stop Rate vs. Median Stop Latency
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)

    colors = ["#e74c3c", "#f39c12", "#2ecc71"]
    markers = ["s", "^", "o"]

    for i, p in enumerate(policies):
        ax.errorbar(
            delays[i], fs_rates[i],
            xerr=[[delay_err_low[i]], [delay_err_high[i]]],
            yerr=[[fs_err_low[i]], [fs_err_high[i]]],
            fmt=markers[i], color=colors[i], markersize=12,
            capsize=6, elinewidth=1.8, markeredgecolor="black", markeredgewidth=1.5,
            label=labels[i].replace("\n", " ")
        )
        # Annotation offset
        offset_x = 12 if i != 1 else -80
        offset_y = 4 if i != 2 else 6
        ax.annotate(
            labels[i].replace("\n", " "),
            xy=(delays[i], fs_rates[i]),
            xytext=(delays[i] + offset_x, fs_rates[i] + offset_y),
            fontsize=10, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#cccccc", lw=1)
        )

    # Highlight ideal quadrant
    ax.axhspan(-5, 10, xmin=0, xmax=0.4, color="#2ecc71", alpha=0.08)
    ax.text(210, 4, "Ideal Region\n(Low Latency, Low False-Stops)", fontsize=9, color="#27ae60", fontweight="bold", style="italic")

    ax.set_xlabel("Median Stop Latency on Interruption (ms) [Lower is Faster]", fontsize=12, fontweight="bold")
    ax.set_ylabel("False-Stop Rate on Backchannel (%) [Lower is Better]", fontsize=12, fontweight="bold")
    ax.set_title("The Turn-Taking Trade-Off Frontier: Latency vs. False Interruption\nTest Speakers 4-10 (n=224)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(150, 600)
    ax.set_ylim(-5, 110)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)

    fig.tight_layout()
    chart2_path = CHARTS_DIR / "latency_tradeoff.png"
    plt.savefig(chart2_path)
    plt.close()
    print(f"📈 Saved Chart 2 to {chart2_path}")

if __name__ == "__main__":
    main()
