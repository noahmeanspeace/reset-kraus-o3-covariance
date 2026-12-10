"""Render the audited rank transcripts and exact first nonzero HTE coefficients."""
import csv
from fractions import Fraction
from scripts.storage import ROOT, read_json


def main():
    from src.runtime_budget import limit_job
    job, _ = limit_job(workers=0)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator
    aroot = ROOT / "wielandt/results"
    hte = read_json(ROOT / "gks2_o3/results/hte.json", [])
    samples = read_json(aroot / "checkpoint.json", {})["samples"]
    cols = ("dimension", "cursor", "family", "ordinal", "threshold", "modular_upper",
            "last_mod_rank", "status", "q_index", "file")
    with (aroot / "samples.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(samples)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.8), width_ratios=(1.25, 1),
                                layout="constrained")
    colors = {"sanz":"#34687d", "reset":"#c35d2b", "yu":"#696297"}
    styles = {"sanz":"-", "reset":"--", "yu":":"}
    for row in samples:
        if row["dimension"] != 5 or row.get("file") is None or row["family"] not in colors:
            continue
        record = read_json(aroot / row["file"], {})["record"]
        ranks = record["certificate"]["span"]["ranks"]
        family = row["family"]
        ax.step(range(1, len(ranks)+1), ranks, where="mid", color=colors[family],
                linestyle=styles[family], label=f"{family.capitalize()}   w = {len(ranks)}",
                linewidth=2)
    ax.set(title="Exact word spans in dimension 5", xlabel="Homogeneous length n",
           ylabel="Dimension of the word span")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.grid(axis="y", alpha=.18)
    ax.legend(frameon=False)
    ordered = list(reversed(hte))
    bx.set(xlim=(0, 2), ylim=(0, len(hte)), yticks=[i+.5 for i in range(len(hte))],
           yticklabels=[r["case_id"] for r in ordered], xticks=[.5, 1.5],
           xticklabels=["Dot product", "Longitudinal"], title="First nonzero HTE coefficients")
    tint = ["#f3eee6", "#e5ebdf", "#c9dfdb", "#b9d0db", "#a8b9d2", "#cac2dd"]
    for i, row in enumerate(ordered):
        for j, key in enumerate(("dot_dot", "zz_zz")):
            item = row["first_nonzero"][key]
            shade = "#fafafa" if item is None else tint[item["order"]]
            bx.add_patch(Rectangle((j, i), 1, 1, facecolor=shade, edgecolor="white"))
            if item:
                k, coef = item["order"], Fraction(item["value"])
                v = str(coef.numerator) if coef.denominator == 1 else (
                    r"\frac{" + str(coef.numerator) + "}{" + str(coef.denominator) + "}")
                label = "$" + v + (rf"\,\beta^{{{k}}}" if k else "") + "$"
            else:
                label = "0 through " + str(row["order"])
            bx.text(j+.5, i+.5, label, va="center", ha="center")
    bx.tick_params(length=0, pad=5)
    for spine in bx.spines.values():
        spine.set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"results/exact_benchmarks.{ext}", dpi=180,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
