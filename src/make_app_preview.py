"""Create a static Streamlit UI preview image for the project report."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import FIGURES_DIR, ensure_dirs  # noqa: E402


def main() -> Path:
    ensure_dirs()
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7)
    ax.axis("off")
    fig.patch.set_facecolor("#F7F9FC")

    # Window
    ax.add_patch(FancyBboxPatch((0.3, 0.3), 10.4, 6.4, boxstyle="round,pad=0.05",
                                facecolor="white", edgecolor="#D0D7DE", linewidth=2))
    # Header
    ax.add_patch(Rectangle((0.3, 6.1), 10.4, 0.6, facecolor="#0B5FFF"))
    ax.text(0.6, 6.35, "Employee Attrition Prediction  |  AIT511 Problem 3.8",
            color="white", fontsize=12, fontweight="bold", va="center")

    # Tabs
    for i, tab in enumerate(["Predict", "Model Comparison", "Diagnostics", "About"]):
        ax.add_patch(FancyBboxPatch((0.6 + i * 2.3, 5.45), 2.1, 0.4, boxstyle="round,pad=0.02",
                                    facecolor="#0B5FFF" if i == 0 else "#EEF2F7",
                                    edgecolor="#D0D7DE"))
        ax.text(1.65 + i * 2.3, 5.65, tab, ha="center", va="center",
                color="white" if i == 0 else "#333", fontsize=9)

    ax.text(0.6, 5.1, "Enter employee attributes", fontsize=11, fontweight="bold")
    ax.text(0.6, 4.8, "Loaded final model: svc", fontsize=9, color="#555")

    # Input cards
    fields = [
        ("Age", "36"), ("OverTime", "Yes"), ("MonthlyIncome", "6500"),
        ("JobRole", "Sales Executive"), ("YearsAtCompany", "5"), ("JobSatisfaction", "2"),
    ]
    for i, (lab, val) in enumerate(fields):
        x = 0.6 + (i % 3) * 3.3
        y = 3.7 - (i // 3) * 1.1
        ax.add_patch(FancyBboxPatch((x, y), 3.0, 0.9, boxstyle="round,pad=0.03",
                                    facecolor="#F6F8FA", edgecolor="#D0D7DE"))
        ax.text(x + 0.15, y + 0.55, lab, fontsize=8, color="#666")
        ax.text(x + 0.15, y + 0.2, val, fontsize=11, fontweight="bold")

    # Predict button
    ax.add_patch(FancyBboxPatch((0.6, 1.7), 3.2, 0.55, boxstyle="round,pad=0.03",
                                facecolor="#E45756", edgecolor="#E45756"))
    ax.text(2.2, 1.97, "Predict attrition risk", ha="center", va="center",
            color="white", fontsize=10, fontweight="bold")

    # Result
    ax.add_patch(FancyBboxPatch((4.2, 1.2), 6.0, 1.3, boxstyle="round,pad=0.03",
                                facecolor="#FFF5F5", edgecolor="#E45756"))
    ax.text(4.45, 2.1, "Prediction: Likely to leave (Attrition = Yes)",
            fontsize=11, fontweight="bold", color="#9B1C1C")
    ax.text(4.45, 1.7, "Estimated probability of attrition: 62.4%", fontsize=10)
    ax.add_patch(Rectangle((4.45, 1.4), 3.5, 0.15, facecolor="#FECACA"))
    ax.add_patch(Rectangle((4.45, 1.4), 2.2, 0.15, facecolor="#E45756"))

    ax.text(0.6, 0.7,
            "Disclaimer: synthetic IBM HR data; educational use only; not a causal HR decision tool.",
            fontsize=8, color="#666")

    out = FIGURES_DIR / "14_streamlit_app_preview.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Wrote {out}")
    return out


if __name__ == "__main__":
    main()
