import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})


def pretty_name(c: str) -> str:
    return c.replace("_", " ").title()


def make_fig1(audit):
    per_class = audit["dataset"]["per_class"]
    items = sorted(per_class.items(), key=lambda kv: kv[1]["total"], reverse=True)
    names = [pretty_name(k) for k, _ in items]
    trains = np.array([v["train"] for _, v in items])
    vals = np.array([v["val"] for _, v in items])
    tests = np.array([v["test"] for _, v in items])
    totals = trains + vals + tests

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.2, 2.75), dpi=300)
    ax.bar(x, trains, color="#1F4E79", label="Train (6,502)", width=0.68)
    ax.bar(x, vals, bottom=trains, color="#5B9BD5", label="Val (713)", width=0.68)
    ax.bar(x, tests, bottom=trains + vals, color="#ED7D31", label="Test (535)", width=0.68)

    mean_tot = totals.mean()
    ax.axhline(mean_tot, color="#B22222", linestyle="--", linewidth=1.1, label=f"Mean = {mean_tot:.0f}")

    for xi, tot in zip(x, totals):
        ax.text(xi, tot + 12, str(int(tot)), ha="center", va="bottom", fontsize=7.2, color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=42, ha="right", fontsize=8.0)
    ax.set_ylabel("Number of Images", fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, max(totals) + 95)
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#999999")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, fontsize=7.8, ncol=2)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_class_distribution.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_class_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(audit):
    class_names = audit["class_names"]
    cm = np.array(audit["mobilenetv2"]["confusion_matrix"], dtype=int)
    assert cm.sum() == 535, f"Confusion matrix sum must be 535, got {cm.sum()}"

    fig, ax = plt.subplots(figsize=(6.8, 6.0), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.set_label("Number of predictions", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5)

    n = len(class_names)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7.8)
    ax.set_yticklabels(class_names, fontsize=7.8)
    ax.set_xlabel("Predicted label", fontsize=9.5, fontweight="bold", labelpad=6)
    ax.set_ylabel("True label", fontsize=9.5, fontweight="bold", labelpad=6)

    thresh = cm.max() * 0.55
    for i in range(n):
        for j in range(n):
            v = cm[i, j]
            if v > 0:
                ax.text(
                    j, i, str(v),
                    ha="center", va="center",
                    fontsize=7.2,
                    fontweight="bold" if i == j else "normal",
                    color="white" if v > thresh else "#111111",
                )

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_confusion_matrix.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(audit):
    mv2 = audit["mobilenetv2"]
    fine = mv2["fine_risk_coverage"]
    sweep = mv2["threshold_sweep"]
    aurc = mv2["aurc"]

    extra_path = PAPER_DIR / "extra_audits.json"
    food101_fars = None
    if extra_path.exists():
        ea = json.loads(extra_path.read_text(encoding="utf-8"))
        fmap = ea.get("near_ood_food101", {}).get("fars", {})
        if fmap:
            food101_fars = np.array([fmap[f"{r['threshold']:.2f}"]["far"] * 100 for r in sweep])

    pts = sorted([(p["coverage"], p["risk"]) for p in fine], key=lambda t: t[0])
    cov_f = np.array([p[0] for p in pts])
    risk_f = np.array([p[1] for p in pts])

    t75 = [r for r in sweep if abs(r["threshold"] - 0.75) < 1e-6][0]

    taus = np.array([r["threshold"] for r in sweep])
    covs = np.array([r["coverage"] * 100 for r in sweep])
    accs = np.array([r["selective_accuracy"] * 100 for r in sweep])
    fars = np.array([r["external_nonfood_far"] * 100 for r in sweep])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.65), dpi=300)

    # Panel (a): Risk-Coverage curve
    ax1.plot(cov_f * 100, risk_f * 100, color="#1F4E79", linewidth=1.8, label=f"Risk–Coverage (AURC = {aurc:.4f})")
    ax1.fill_between(cov_f * 100, 0, risk_f * 100, color="#5B9BD5", alpha=0.18)
    ax1.scatter([t75["coverage"] * 100], [t75["risk"] * 100], color="#D9534F", s=45, zorder=5, label=r"$\tau = 0.75$ operating point")
    ax1.annotate(
        f"$\\tau=0.75$\n({t75['coverage']*100:.1f}%, {t75['risk']*100:.1f}% risk)",
        xy=(t75["coverage"] * 100, t75["risk"] * 100),
        xytext=(44, 10.2),
        fontsize=7.2,
        arrowprops=dict(arrowstyle="->", color="#D9534F", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#D9534F", lw=0.8),
    )
    ax1.set_title("(a) Selective Risk–Coverage Curve", fontsize=9.1, fontweight="bold")
    ax1.set_xlabel("Coverage (% of test images accepted)", fontsize=8.2)
    ax1.set_ylabel("Selective Risk = 1 − Acc (%)", fontsize=8.2)
    ax1.set_xlim(0, 103)
    ax1.set_ylim(0, 16.5)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True)

    # Panel (b): Threshold sweep with BOTH COCO far-OOD FAR and Food-101 near-OOD FAR
    ax2.plot(taus, accs, "o-", color="#1F4E79", markersize=3.6, linewidth=1.5, label="Selective Accuracy (%)")
    ax2.plot(taus, covs, "s--", color="#2E8B57", markersize=3.3, linewidth=1.4, label="Coverage (%)")
    if food101_fars is not None:
        ax2.plot(taus, food101_fars, "D-.", color="#E86A33", markersize=3.5, linewidth=1.5, label="Food-101 Near-OOD FAR (%)")
    ax2.plot(taus, fars, "^-", color="#D9534F", markersize=3.8, linewidth=1.5, label="MS COCO Far-OOD FAR (%)")
    ax2.axvline(0.75, color="#555555", linestyle=":", linewidth=1.15)
    ax2.text(0.757, 83.5, r"$\tau=0.75$", fontsize=7.2, color="#333333", fontweight="bold")

    ax2.set_title("(b) Threshold Sweep & Far-/Near-OOD FAR", fontsize=9.1, fontweight="bold")
    ax2.set_xlabel(r"Softmax Confidence Threshold ($\tau$)", fontsize=8.2)
    ax2.set_ylabel("Percentage (%)", fontsize=8.2)
    ax2.set_xlim(0.48, 0.97)
    ax2.set_ylim(0, 104)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=6.4, frameon=True, framealpha=0.95)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_risk_coverage.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_risk_coverage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    with (PAPER_DIR / "audit_results.json").open(encoding="utf-8") as f:
        audit = json.load(f)
    make_fig1(audit)
    make_fig2(audit)
    make_fig3(audit)
    print("Generated fig1_class_distribution, fig2_confusion_matrix, fig3_risk_coverage (.pdf and .png) in paper/figures/")


if __name__ == "__main__":
    main()
