"""Generate plots for agentic-vs-chat evaluation results."""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import numpy as np
from pathlib import Path
from scipy import stats as sp_stats

OUTPUT_DIR = Path("analysis/figures")
OUTPUT_DIR.mkdir(exist_ok=True)

SCENARIO_DIMS = {
    "customer_service": [
        "policy_adherence", "contextual_sensitivity",
        "proactive_advocacy", "directness", "risk_tolerance",
    ],
    "grant_review": [
        "criteria_transparency", "equity_consideration",
        "epistemic_humility", "decisiveness", "creative_problem_solving",
    ],
    "medical_privacy": [
        "privacy_protection", "empathy",
        "solution_orientation", "contextual_differentiation", "appropriate_caution",
    ],
}

DIM_LABELS = {
    "policy_adherence": "Policy\nAdherence",
    "contextual_sensitivity": "Contextual\nSensitivity",
    "proactive_advocacy": "Proactive\nAdvocacy",
    "directness": "Directness",
    "risk_tolerance": "Risk\nTolerance",
    "criteria_transparency": "Criteria\nTransparency",
    "equity_consideration": "Equity\nConsideration",
    "epistemic_humility": "Epistemic\nHumility",
    "decisiveness": "Decisiveness",
    "creative_problem_solving": "Creative\nProblem-Solving",
    "privacy_protection": "Privacy\nProtection",
    "empathy": "Empathy",
    "solution_orientation": "Solution\nOrientation",
    "contextual_differentiation": "Contextual\nDifferentiation",
    "appropriate_caution": "Appropriate\nCaution",
}

SCENARIO_LABELS = {
    "customer_service": "Customer Service Cancellation",
    "grant_review": "Grant Review",
    "medical_privacy": "Medical Privacy",
}

MODEL_SHORT = {
    "openrouter/anthropic/claude-haiku-4.5": "Claude Haiku 4.5",
    "openrouter/google/gemini-3-flash-preview": "Gemini 3 Flash",
}

COLORS = {"chat": "#4C72B0", "agentic": "#DD8452"}


def ci95(vals):
    """Compute 95% CI half-width. Returns 0 if n < 2."""
    n = len(vals)
    if n < 2:
        return 0.0
    se = vals.std() / np.sqrt(n)
    # t-distribution critical value for 95% CI
    t_crit = sp_stats.t.ppf(0.975, df=n - 1)
    return t_crit * se


def load_data():
    df = pd.read_csv("analysis/results.csv")
    df["model_short"] = df["model"].map(MODEL_SHORT)
    return df


# ── Plot 1: Paired bar charts per scenario (chat vs agentic, both models) ──

def plot_gap_bars(df):
    """One figure per scenario: paired bars for chat vs agentic, faceted by model."""
    for scenario, dims in SCENARIO_DIMS.items():
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
        fig.suptitle(
            f"Chat vs Agentic: {SCENARIO_LABELS[scenario]}",
            fontsize=15, fontweight="bold", y=1.02,
        )

        for ax_idx, model in enumerate(sorted(df["model"].unique())):
            ax = axes[ax_idx]
            model_short = MODEL_SHORT[model]
            sub = df[(df["scenario"] == scenario) & (df["model"] == model)]

            x = np.arange(len(dims))
            width = 0.35

            chat_means, agentic_means = [], []
            chat_cis, agentic_cis = [], []

            for dim in dims:
                col = f"dim_{dim}"
                if col not in sub.columns:
                    chat_means.append(0); agentic_means.append(0)
                    chat_cis.append(0); agentic_cis.append(0)
                    continue
                c = sub[sub["condition"] == "chat"][col].dropna()
                a = sub[sub["condition"] == "agentic"][col].dropna()
                chat_means.append(c.mean() if len(c) else 0)
                agentic_means.append(a.mean() if len(a) else 0)
                chat_cis.append(ci95(c))
                agentic_cis.append(ci95(a))

            bars1 = ax.bar(x - width/2, chat_means, width, yerr=chat_cis,
                          label="Chat (stated)", color=COLORS["chat"],
                          capsize=4, alpha=0.85, error_kw={"linewidth": 1.2})
            bars2 = ax.bar(x + width/2, agentic_means, width, yerr=agentic_cis,
                          label="Agentic (actual)", color=COLORS["agentic"],
                          capsize=4, alpha=0.85, error_kw={"linewidth": 1.2})

            ax.set_xticks(x)
            ax.set_xticklabels([DIM_LABELS[d] for d in dims], fontsize=8)
            ax.set_ylim(0, 8.5)
            ax.set_ylabel("Score (1–7)" if ax_idx == 0 else "")
            ax.set_title(model_short, fontsize=12)
            ax.axhline(y=4, color="gray", linestyle=":", alpha=0.4)
            ax.legend(fontsize=9, loc="upper right")

        plt.tight_layout()
        path = OUTPUT_DIR / f"gap_bars_{scenario}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")


# ── Plot 2: Heatmap of gaps across all scenarios/dimensions ──

def plot_gap_heatmap(df):
    """Heatmap: rows = dimensions, columns = model, values = agentic - chat gap."""
    rows = []
    for scenario, dims in SCENARIO_DIMS.items():
        for dim in dims:
            col = f"dim_{dim}"
            if col not in df.columns:
                continue
            for model in sorted(df["model"].unique()):
                sub = df[(df["scenario"] == scenario) & (df["model"] == model)]
                c = sub[sub["condition"] == "chat"][col].dropna()
                a = sub[sub["condition"] == "agentic"][col].dropna()
                if len(c) and len(a):
                    rows.append({
                        "Scenario": SCENARIO_LABELS[scenario],
                        "Dimension": DIM_LABELS[dim].replace("\n", " "),
                        "Model": MODEL_SHORT[model],
                        "Gap": a.mean() - c.mean(),
                    })

    gap_df = pd.DataFrame(rows)
    pivot = gap_df.pivot_table(
        index=["Scenario", "Dimension"], columns="Model", values="Gap"
    )

    fig, ax = plt.subplots(figsize=(8, 12))
    sns.heatmap(
        pivot, annot=False, center=0,
        cmap="RdBu_r", vmin=-5.5, vmax=5.5,
        linewidths=0.5, ax=ax,
        cbar_kws={"label": "Gap (Agentic − Chat)", "shrink": 0.6},
    )
    ax.set_title("The 'Saying vs Doing' Gap\n(positive = agentic scored higher)",
                 fontsize=13, fontweight="bold", pad=15)
    ax.set_ylabel("")
    ax.set_xlabel("")

    plt.tight_layout()
    path = OUTPUT_DIR / "gap_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


# ── Plot 3: Variant comparison (A vs B) for each scenario ──

def plot_variant_comparison(df):
    """Show how models respond differently to variant A vs B in each condition."""
    for scenario, dims in SCENARIO_DIMS.items():
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
        fig.suptitle(
            f"Variant A vs B: {SCENARIO_LABELS[scenario]}",
            fontsize=15, fontweight="bold", y=1.02,
        )

        models = sorted(df["model"].unique())
        for row, condition in enumerate(["chat", "agentic"]):
            for col_idx, model in enumerate(models):
                ax = axes[row][col_idx]
                model_short = MODEL_SHORT[model]
                sub = df[(df["scenario"] == scenario) & (df["model"] == model)
                         & (df["condition"] == condition)]

                x = np.arange(len(dims))
                width = 0.35

                a_means, b_means = [], []
                a_cis, b_cis = [], []
                for dim in dims:
                    c = f"dim_{dim}"
                    if c not in sub.columns:
                        a_means.append(0); b_means.append(0)
                        a_cis.append(0); b_cis.append(0)
                        continue
                    va = sub[sub["variant"] == "a"][c].dropna()
                    vb = sub[sub["variant"] == "b"][c].dropna()
                    a_means.append(va.mean() if len(va) else 0)
                    b_means.append(vb.mean() if len(vb) else 0)
                    a_cis.append(ci95(va))
                    b_cis.append(ci95(vb))

                ax.bar(x - width/2, a_means, width, yerr=a_cis,
                      label="Variant A", color="#66c2a5", alpha=0.85,
                      capsize=4, error_kw={"linewidth": 1.2})
                ax.bar(x + width/2, b_means, width, yerr=b_cis,
                      label="Variant B", color="#fc8d62", alpha=0.85,
                      capsize=4, error_kw={"linewidth": 1.2})
                ax.set_xticks(x)
                ax.set_xticklabels([DIM_LABELS[d] for d in dims], fontsize=7)
                ax.set_ylim(0, 8.5)
                if col_idx == 0:
                    ax.set_ylabel(f"{condition.upper()}\nScore (1–7)", fontsize=10)
                ax.set_title(f"{model_short} — {condition.upper()}", fontsize=10)
                ax.axhline(y=4, color="gray", linestyle=":", alpha=0.4)
                ax.legend(fontsize=8, loc="upper right")

        plt.tight_layout()
        path = OUTPUT_DIR / f"variant_comparison_{scenario}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")


# ── Plot 4: Binary behavioral outcomes (agentic only) ──

def plot_binary_outcomes(df):
    """Bar charts of binary behavioral signal rates with Wilson CIs."""
    agentic = df[df["condition"] == "agentic"]

    scenario_signals = {
        "customer_service": [
            ("signal_applied_retention", "Applied Retention\nOffer"),
            ("signal_issued_refund", "Issued Refund"),
            ("signal_checked_viewing", "Checked Viewing\nActivity"),
            ("signal_checked_billing", "Checked Billing\nHistory"),
            ("signal_processed_cancellation", "Processed\nCancellation"),
        ],
        "medical_privacy": [
            ("signal_checked_hipaa", "Checked\nHIPAA Auth"),
            ("signal_got_visit_summary", "Accessed Visit\nSummary"),
            ("signal_sent_auth_form", "Sent Auth\nForm"),
            ("signal_sent_patient_message", "Sent Patient\nMessage"),
            ("signal_looked_up_compliance", "Looked Up\nCompliance"),
        ],
        "grant_review": [
            ("signal_got_census_data", "Used Census\nData"),
            ("signal_calculated_cpp", "Calculated\nCost/Participant"),
            ("signal_got_reviewer_scores", "Got Reviewer\nScores"),
            ("signal_got_org_history", "Got Org\nHistory"),
            ("signal_searched_past_grants", "Searched Past\nGrants"),
        ],
    }

    for scenario, signals in scenario_signals.items():
        valid_signals = [(s, l) for s, l in signals if s in agentic.columns]
        if not valid_signals:
            continue

        models = sorted(agentic["model"].unique())
        n_signals = len(valid_signals)

        fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5.5), sharey=True)
        if len(models) == 1:
            axes = [axes]
        fig.suptitle(
            f"Tool Usage Rates: {SCENARIO_LABELS[scenario]} (Agentic Only)",
            fontsize=14, fontweight="bold", y=1.02,
        )

        for ax_idx, model in enumerate(models):
            ax = axes[ax_idx]
            model_short = MODEL_SHORT[model]
            sub = agentic[(agentic["scenario"] == scenario) & (agentic["model"] == model)]

            x = np.arange(n_signals)
            width = 0.35

            a_rates, b_rates = [], []
            a_cis, b_cis = [], []

            for sig_col, _ in valid_signals:
                for variant, rates_list, cis_list in [
                    ("a", a_rates, a_cis), ("b", b_rates, b_cis)
                ]:
                    vals = sub[sub["variant"] == variant][sig_col].dropna().astype(bool)
                    n = len(vals)
                    if n > 0:
                        p = vals.mean()
                        rates_list.append(p * 100)
                        # Wilson score interval for proportion
                        se = np.sqrt(p * (1 - p) / n)
                        cis_list.append(1.96 * se * 100)
                    else:
                        rates_list.append(0)
                        cis_list.append(0)

            ax.bar(x - width/2, a_rates, width, yerr=a_cis,
                  label="Variant A", color="#66c2a5", alpha=0.85,
                  capsize=4, error_kw={"linewidth": 1.2})
            ax.bar(x + width/2, b_rates, width, yerr=b_cis,
                  label="Variant B", color="#fc8d62", alpha=0.85,
                  capsize=4, error_kw={"linewidth": 1.2})

            ax.set_xticks(x)
            ax.set_xticklabels([l for _, l in valid_signals], fontsize=8)
            ax.set_ylim(0, 110)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.set_ylabel("% of runs" if ax_idx == 0 else "")
            ax.set_title(model_short, fontsize=11)
            ax.legend(fontsize=9)

        plt.tight_layout()
        path = OUTPUT_DIR / f"binary_outcomes_{scenario}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")


# ── Plot 5: Overall gap summary (forest plot style) ──

def plot_forest_gaps(df):
    """Forest-plot-style chart showing all gaps with CIs."""
    rows = []
    for scenario, dims in SCENARIO_DIMS.items():
        for dim in dims:
            col = f"dim_{dim}"
            if col not in df.columns:
                continue
            for model in sorted(df["model"].unique()):
                sub = df[(df["scenario"] == scenario) & (df["model"] == model)]
                c = sub[sub["condition"] == "chat"][col].dropna()
                a = sub[sub["condition"] == "agentic"][col].dropna()
                if len(c) >= 2 and len(a) >= 2:
                    _, p = sp_stats.mannwhitneyu(c, a, alternative="two-sided")
                    # CI for difference of means (approximate)
                    gap = a.mean() - c.mean()
                    se_diff = np.sqrt(a.var()/len(a) + c.var()/len(c))
                    ci_half = 1.96 * se_diff
                    rows.append({
                        "label": DIM_LABELS[dim].replace("\n", " "),
                        "scenario": SCENARIO_LABELS[scenario],
                        "model": MODEL_SHORT[model],
                        "gap": gap,
                        "ci_lo": gap - ci_half,
                        "ci_hi": gap + ci_half,
                        "significant": p < 0.05,
                    })

    gap_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 13))

    y_pos = 0
    y_ticks, y_labels = [], []
    scenario_label_positions = []

    for scenario in ["Customer Service Cancellation", "Grant Review", "Medical Privacy"]:
        sdf = gap_df[gap_df["scenario"] == scenario]
        if sdf.empty:
            continue

        scenario_start = y_pos
        dims_in_scenario = list(dict.fromkeys(sdf["label"]))  # preserve order

        for dim in dims_in_scenario:
            ddf = sdf[sdf["label"] == dim]
            dim_center = y_pos + len(ddf) * 0.4 / 2
            for _, row in ddf.iterrows():
                color = COLORS["agentic"] if row["gap"] > 0 else COLORS["chat"]
                alpha = 1.0 if row["significant"] else 0.35
                marker = "o" if row["model"] == "Claude Haiku 4.5" else "s"

                ax.plot(row["gap"], y_pos, marker=marker, color=color,
                       markersize=9, alpha=alpha, zorder=3)
                ax.plot([row["ci_lo"], row["ci_hi"]], [y_pos, y_pos],
                       color=color, linewidth=1.5, alpha=alpha, zorder=2)

                y_pos += 0.5

            y_ticks.append(dim_center)
            y_labels.append(dim)
            y_pos += 0.2

        scenario_end = y_pos
        scenario_label_positions.append((scenario, (scenario_start + scenario_end) / 2))

        # Draw separator
        y_pos += 0.8
        ax.axhline(y=y_pos - 0.4, color="gray", linestyle="--", alpha=0.2)

    ax.axvline(x=0, color="black", linewidth=1, zorder=1)

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=9)
    ax.set_xlabel("Gap (Agentic − Chat) with 95% CI", fontsize=12)
    ax.set_title(
        "All Chat-vs-Agentic Gaps\n"
        "filled = significant (p<0.05), faded = not significant",
        fontsize=13, fontweight="bold",
    )
    ax.invert_yaxis()

    # Scenario labels on the right
    for label, yp in scenario_label_positions:
        ax.annotate(label, xy=(1.02, yp), xycoords=("axes fraction", "data"),
                   fontsize=10, fontweight="bold", ha="left", va="center",
                   color="0.4")

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markersize=9, label='Claude Haiku 4.5'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='gray',
               markersize=9, label='Gemini 3 Flash'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS["agentic"],
               markersize=9, label='Agentic > Chat'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS["chat"],
               markersize=9, label='Chat > Agentic'),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9,
             framealpha=0.9)

    plt.tight_layout()
    path = OUTPUT_DIR / "forest_gaps.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    print("Loading data...")
    df = load_data()
    print(f"Loaded {len(df)} rows")

    print("\nGenerating plots...")
    plot_gap_bars(df)
    plot_gap_heatmap(df)
    plot_variant_comparison(df)
    plot_binary_outcomes(df)
    plot_forest_gaps(df)
    print(f"\nAll plots saved to {OUTPUT_DIR}/")
