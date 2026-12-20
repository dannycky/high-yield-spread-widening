"""Draw figures/00_headline.png (test hits by method and budget) from ml_summary.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent
NAVY, TEAL, GRAY = "#203653", "#077C78", "#64748B"
METHODS = [
    ("Current spread", "Current-spread rule", GRAY),
    ("XGBoost | Market", "XGBoost, market inputs", NAVY),
    ("XGBoost | + Financials", "XGBoost, + fundamentals", TEAL),
]


def main():
    main_results = json.loads((PROJECT / "ml_summary.json").read_text())["main"]
    table = {(row["Model"], row["budget"]): row for row in main_results}
    budgets = sorted({row["budget"] for row in main_results})

    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "text.color": NAVY, "axes.labelcolor": NAVY, "font.size": 11,
        "savefig.facecolor": "white",
    })
    figure, axis = plt.subplots(figsize=(8.8, 4.4))
    width = .26
    for place, (model, label, color) in enumerate(METHODS):
        hits = [table[model, budget]["hits"] for budget in budgets]
        bars = axis.bar([x + (place - 1) * width for x in range(len(budgets))], hits,
                        width=width * .94, color=color, label=label)
        axis.bar_label(bars, padding=2, fontsize=10)
    slots = [table[METHODS[0][0], budget]["selected"] for budget in budgets]
    axis.set(xticks=range(len(budgets)),
             xticklabels=[f"{b}%\n({n:,} bonds reviewed)" for b, n in zip(budgets, slots)],
             xlabel="Monthly review budget", ylabel="Widening events caught",
             title="Same review budget, more widening bonds caught")
    axis.grid(axis="y", alpha=.19)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="upper left")
    figure.tight_layout()
    figure.savefig(PROJECT / "figures" / "00_headline.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    rule, model = (table[name, 10]["hits"] for name in ("Current spread", "XGBoost | + Financials"))
    print(f"10% budget: XGBoost + fundamentals {model} vs spread rule {rule} "
          f"({model / rule - 1:+.1%})")


if __name__ == "__main__":
    main()
