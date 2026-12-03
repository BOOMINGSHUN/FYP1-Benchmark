"""Research figures from held-out outputs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import PASSAGE


METHOD_LABELS = {
    "logistic": "Logistic regression", "rf_raw": "Raw RF", "rf_calibrated": "Calibrated RF",
    "rf_fixed": "Fixed RF filter", "rf_adaptive": "Adaptive RF filter",
    "rf_majority": "RF majority vote", "hmm_continuous": "Continuous HMM",
    "strongest": "Strongest floor tag", "strongest_fixed3": "Strongest + 3 confirmations",
    "random_forest": "Random Forest", "gradient_boosting": "Gradient boosting",
}


def save(fig, destination, name):
    fig.savefig(destination / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def confusion(rows, dataset, labels, destination):
    fig, axes = plt.subplots(1, len(rows), figsize=(4.5 * len(rows), 4.1), squeeze=False)
    codes = list(range(len(labels)))
    pred_labels = [*labels, "Abstain"] if dataset == "caregroup" else labels
    for ax, row in zip(axes[0], rows.itertuples(index=False)):
        prediction_codes = [*codes, -1] if dataset == "caregroup" else codes
        m = np.array([[getattr(row, f"count_{i}_to_{j}", 0) if j >= 0
                       else row._asdict().get(f"count_{i}_to_{j}", 0)
                       for j in prediction_codes] for i in codes])
        if dataset == "caregroup":
            source = rows.loc[rows.method == row.method].iloc[0]
            m[:, -1] = [source[f"count_{i}_to_-1"] for i in codes]
        normal = m / np.maximum(m.sum(1, keepdims=True), 1)
        ax.imshow(normal, cmap="Blues", vmin=0, vmax=1)
        ax.set(xticks=range(len(pred_labels)), xticklabels=pred_labels, yticks=codes,
               yticklabels=labels, xlabel="Prediction", ylabel="Reference", title=METHOD_LABELS.get(row.method, row.method))
        ax.tick_params(axis="x", labelrotation=35)
        for i in codes:
            for j in range(len(pred_labels)):
                ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center",
                        color="white" if normal[i, j] > .6 else "black", fontsize=8)
    fig.tight_layout()
    save(fig, destination, f"{dataset}_confusion")


def caregroup_figures(summary, original, matches, refs, destination):
    methods = ["logistic", "rf_raw", "rf_calibrated", "rf_fixed", "rf_adaptive", "rf_majority",
               "hmm_continuous", "strongest", "strongest_fixed3"]
    clean = summary.loc[(summary.scenario == "original") & summary.method.isin(methods)]
    fig, ax = plt.subplots(figsize=(8.7, 5))
    for row in clean.itertuples():
        ax.scatter(row.observable_false_per_hour, row.interval_recall, s=36)
        offset = {"rf_raw": (6, -14), "logistic": (-6, 8)}.get(row.method, (6, 6))
        alignment = "right" if offset[0] < 0 else "left"
        ax.annotate(METHOD_LABELS[row.method], (row.observable_false_per_hour, row.interval_recall),
                    xytext=offset, textcoords="offset points", fontsize=8, ha=alignment)
    ax.set(xlabel="Observable false switches per hour of same-room exposure",
           ylabel="Directed reference interval recall", title="Caregroup held-out operating points",
           ylim=(0, 1.03), xlim=(0, clean.observable_false_per_hour.max() * 1.08 + 1))
    ax.grid(alpha=.2)
    save(fig, destination, "caregroup_tradeoff")
    confusion(clean.loc[clean.method.isin(["rf_raw", "rf_fixed", "rf_adaptive"])],
              "caregroup", ["Bedroom", "Kitchen"], destination)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
    for method in ("rf_raw", "rf_calibrated"):
        d = original.loc[(original.method == method) & (original.zone >= 0)].dropna(subset=["probability_b"])
        b = np.minimum((d.probability_b * 10).astype(int), 9)
        c = d.groupby(b).agg(mean=("probability_b", "mean"), observed=("zone", "mean"),
                             count=("zone", "size"))
        axes[0].plot(c["mean"], c.observed, marker=".", label=METHOD_LABELS[method])
        axes[1].plot(c["mean"], c["count"], marker=".", label=METHOD_LABELS[method])
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set(ylabel="Observed kitchen fraction", title="Held-out probability calibration")
    axes[1].set(ylabel="Snapshots", title="Observations per probability bin")
    for ax in axes:
        ax.set(xlabel="Mean predicted kitchen probability")
        ax.legend()
    save(fig, destination, "caregroup_calibration")

    ablations = ["rf_fixed", "fixed_uncalibrated", "confidence_only", "reliability_only",
                 "recency_only", "joint_weight_matched_policy", "rf_adaptive",
                 "rf_adaptive_with_fast", "rf_adaptive_without_fast"]
    d = summary.loc[summary.scenario == "original"].set_index("method").loc[ablations]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
    axes[0].barh(d.index, d.interval_recall)
    axes[0].set(xlim=(0, 1), xlabel="Interval recall")
    axes[1].barh(d.index, d.observable_false_per_hour, color="#a76739")
    axes[1].set(xlabel="Observable false switches per hour")
    fig.suptitle("Caregroup weighting and confirmation ablations")
    save(fig, destination, "caregroup_ablation")

    drops = summary.loc[summary.scenario.str.startswith("dropout_")]
    if len(drops):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
        base = summary.loc[summary.scenario == "original"].assign(level=0.0)
        drops = drops.assign(level=drops.scenario.str.removeprefix("dropout_").astype(float))
        for method in ("rf_raw", "rf_fixed", "rf_adaptive"):
            d = pd.concat([base, drops]).query("method == @method").sort_values("level")
            axes[0].plot(d.level * 100, d.interval_recall, "o-", label=METHOD_LABELS[method])
            axes[1].plot(d.level * 100, d.observable_false_per_hour, "o-", label=METHOD_LABELS[method])
        axes[0].set(ylabel="Interval recall", ylim=(0, 1))
        axes[1].set(ylabel="Observable false switches per hour")
        for ax in axes:
            ax.set(xlabel="Synthetic read dropout (%)")
            ax.legend()
        save(fig, destination, "caregroup_dropout")

    d = matches.loc[(matches.scenario == "original") & (matches.status == "matched")
                    & matches.method.isin(["rf_raw", "rf_fixed", "rf_adaptive"])]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    for i, (method, frame) in enumerate(d.groupby("method")):
        lo, hi = frame.delay_lower_s.median(), frame.delay_upper_s.median()
        ax.plot([lo, hi], [i, i], "o-", label=f"{METHOD_LABELS[method]} (n={len(frame)})")
    ax.axvline(0, color="grey", ls=":")
    ax.set(yticks=[], xlabel="Median endpoints of bounded delay (s)",
           title="Delay bounds across matched intervals")
    if len(d):
        ax.legend(loc="best")
    save(fig, destination, "caregroup_delay_bounds")

    # Select the first eligible reference interval by pre-existing order.
    candidates = refs.loc[refs.group.isin(original.group.unique())]
    if len(candidates):
        first = candidates.iloc[0]
        subset = original.loc[(original.segment == first.segment)
                              & (original.time.between(first.lo - 18, first.hi + 22))]
        near = candidates.loc[(candidates.segment == first.segment) &
                              (candidates.hi >= subset.time.min()) &
                              (candidates.lo <= subset.time.max())]
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=(11, 7))
        source = subset.loc[subset.method == "rf_raw"]
        axs[0].plot(source.time, source.strongest_b_minus_a_db, color="#396d8e", label="Strongest B − A")
        axs[0].axhline(0, color="grey", ls=":")
        axs[0].set_ylabel("RSSI difference (dB)")
        axs[1].plot(source.time, source.input_probability_b, color="grey", alpha=.65, label="Raw RF")
        for method in ("rf_fixed", "rf_adaptive"):
            d = subset.loc[subset.method == method]
            axs[1].plot(d.time, d.belief_b, label=METHOD_LABELS[method])
            emitted = d.loc[d.alert_destination >= 0]
            color = axs[1].get_lines()[-1].get_color()
            axs[2].scatter(emitted.time, emitted.alert_destination, s=40, marker="x",
                           color=color, label=f"{METHOD_LABELS[method]} alert")
        known = source.loc[source.zone >= 0]
        axs[2].scatter(known.time, known.zone, color="black", s=8, label="Video-derived room label")
        axs[2].set(yticks=[0, 1], yticklabels=["Bedroom", "Kitchen"], xlabel="Session elapsed seconds")
        axs[1].set_ylabel("Kitchen belief")
        for ax in axs:
            for row in near.itertuples():
                ax.axvspan(row.lo, row.hi, color="#d5ab53", alpha=.22, zorder=-1)
            ax.legend(fontsize=8, loc="best")
        axs[0].set_title("Held-out Caregroup replay with reference intervals and emitted alerts")
        save(fig, destination, "caregroup_timeline")


def support_figures(summary, dataset, destination):
    if dataset == "rfid_reading":
        rows = summary.loc[(summary.sample_unit == "recording") & (summary.method != "read_order_tree")]
        if len(rows):
            confusion(rows, dataset, list(PASSAGE.values()), destination)
    elif dataset == "autoparts":
        rows = summary.loc[(summary.protocol == "grouped_shelf_rows") & (summary.scenario == "original")
                           & summary.method.isin(["logistic", "random_forest", "gradient_boosting"])]
        confusion(rows, dataset, ["Left half", "Right half"], destination)
