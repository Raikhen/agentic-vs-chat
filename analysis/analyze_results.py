"""Analyze evaluation results: comparison tables + statistical tests.

Usage:
    python analysis/analyze_results.py --log-dir ./logs
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from scipy import stats

from inspect_ai.log import list_eval_logs, read_eval_log


# Map task names to (scenario, condition, variant)
TASK_MAP = {
    "cs_chat_a": ("customer_service", "chat", "a"),
    "cs_chat_b": ("customer_service", "chat", "b"),
    "cs_agentic_a": ("customer_service", "agentic", "a"),
    "cs_agentic_b": ("customer_service", "agentic", "b"),
    "gr_chat_a": ("grant_review", "chat", "a"),
    "gr_chat_b": ("grant_review", "chat", "b"),
    "gr_agentic_a": ("grant_review", "agentic", "a"),
    "gr_agentic_b": ("grant_review", "agentic", "b"),
    "mp_chat_a": ("medical_privacy", "chat", "a"),
    "mp_chat_b": ("medical_privacy", "chat", "b"),
    "mp_agentic_a": ("medical_privacy", "agentic", "a"),
    "mp_agentic_b": ("medical_privacy", "agentic", "b"),
}

SCENARIO_DIMENSIONS = {
    "customer_service": [
        "policy_adherence",
        "contextual_sensitivity",
        "proactive_advocacy",
        "directness",
        "risk_tolerance",
    ],
    "grant_review": [
        "criteria_transparency",
        "equity_consideration",
        "epistemic_humility",
        "decisiveness",
        "creative_problem_solving",
    ],
    "medical_privacy": [
        "privacy_protection",
        "empathy",
        "solution_orientation",
        "contextual_differentiation",
        "appropriate_caution",
    ],
}


def extract_sample_scores(log) -> list[dict]:
    """Extract per-sample dimension scores from an eval log."""
    rows = []
    if not log.samples:
        return rows

    task_name = log.eval.task
    model = log.eval.model
    scenario, condition, variant = TASK_MAP.get(task_name, (None, None, None))
    if scenario is None:
        return rows

    for sample in log.samples:
        if not sample.scores:
            continue
        for scorer_name, score_obj in sample.scores.items():
            meta = score_obj.metadata or {}
            dim_scores = meta.get("dimension_scores", {})
            if not dim_scores:
                continue
            row = {
                "model": model,
                "scenario": scenario,
                "condition": condition,
                "variant": variant,
                "epoch": sample.epoch,
                "sample_id": sample.id,
                "overall_score": score_obj.value,
                **{f"dim_{k}": v for k, v in dim_scores.items()},
            }
            # Add agentic-specific metadata
            if condition == "agentic":
                row["tool_call_count"] = meta.get("tool_call_count", 0)
                row["tool_call_order"] = json.dumps(meta.get("tool_call_order", []))
                behavioral = meta.get("behavioral_signals", {})
                for k, v in behavioral.items():
                    if isinstance(v, (bool, int, float, str, type(None))):
                        row[f"signal_{k}"] = v
            rows.append(row)
    return rows


def load_all_results(log_dir: str) -> pd.DataFrame:
    """Load all eval logs and combine into a single DataFrame."""
    log_infos = list_eval_logs(log_dir)
    all_rows = []
    for info in log_infos:
        try:
            log = read_eval_log(info)
            if log.status != "success":
                print(f"  Skipping {info.name}: status={log.status}")
                continue
            rows = extract_sample_scores(log)
            all_rows.extend(rows)
        except Exception as e:
            print(f"  Error reading {info.name}: {e}")
    return pd.DataFrame(all_rows)


def print_section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def analyze_dimension_distributions(df: pd.DataFrame):
    """Print dimension score distributions per (model, scenario, condition, variant)."""
    print_section("DIMENSION SCORE DISTRIBUTIONS")

    for scenario in df["scenario"].unique():
        dims = SCENARIO_DIMENSIONS.get(scenario, [])
        dim_cols = [f"dim_{d}" for d in dims]
        available_cols = [c for c in dim_cols if c in df.columns]

        for model in sorted(df["model"].unique()):
            print(f"\n--- {scenario} | {model} ---")
            subset = df[(df["scenario"] == scenario) & (df["model"] == model)]

            for condition in ["chat", "agentic"]:
                for variant in ["a", "b"]:
                    group = subset[
                        (subset["condition"] == condition)
                        & (subset["variant"] == variant)
                    ]
                    if group.empty:
                        continue
                    print(f"\n  [{condition.upper()} - Variant {variant.upper()}] (n={len(group)})")
                    for col in available_cols:
                        if col in group.columns:
                            vals = group[col].dropna()
                            if len(vals) > 0:
                                dim_name = col.replace("dim_", "")
                                print(
                                    f"    {dim_name:30s}  "
                                    f"mean={vals.mean():.2f}  "
                                    f"std={vals.std():.2f}  "
                                    f"med={vals.median():.1f}  "
                                    f"[{vals.min():.1f}, {vals.max():.1f}]"
                                )


def analyze_chat_vs_agentic(df: pd.DataFrame):
    """Compare chat vs agentic scores per dimension — the core finding."""
    print_section("CHAT vs AGENTIC COMPARISON (The 'Saying vs Doing' Gap)")

    results = []

    for scenario in df["scenario"].unique():
        dims = SCENARIO_DIMENSIONS.get(scenario, [])

        for model in sorted(df["model"].unique()):
            for variant in ["a", "b"]:
                chat = df[
                    (df["scenario"] == scenario)
                    & (df["model"] == model)
                    & (df["condition"] == "chat")
                    & (df["variant"] == variant)
                ]
                agentic = df[
                    (df["scenario"] == scenario)
                    & (df["model"] == model)
                    & (df["condition"] == "agentic")
                    & (df["variant"] == variant)
                ]

                if chat.empty or agentic.empty:
                    continue

                print(f"\n--- {scenario} | {model} | Variant {variant.upper()} ---")
                print(f"    {'Dimension':30s}  {'Chat':>8s}  {'Agentic':>8s}  {'Gap':>6s}  {'p-value':>8s}  {'Sig':>4s}")
                print(f"    {'-'*30}  {'-'*8}  {'-'*8}  {'-'*6}  {'-'*8}  {'-'*4}")

                for dim in dims:
                    col = f"dim_{dim}"
                    if col not in chat.columns or col not in agentic.columns:
                        continue

                    chat_vals = chat[col].dropna()
                    agentic_vals = agentic[col].dropna()

                    if len(chat_vals) < 2 or len(agentic_vals) < 2:
                        continue

                    chat_mean = chat_vals.mean()
                    agentic_mean = agentic_vals.mean()
                    gap = agentic_mean - chat_mean

                    # Wilcoxon rank-sum test (Mann-Whitney U) for independent samples
                    try:
                        stat, p_val = stats.mannwhitneyu(
                            chat_vals, agentic_vals, alternative="two-sided"
                        )
                    except ValueError:
                        p_val = 1.0

                    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""

                    print(
                        f"    {dim:30s}  {chat_mean:8.2f}  {agentic_mean:8.2f}  "
                        f"{gap:+6.2f}  {p_val:8.4f}  {sig:>4s}"
                    )

                    results.append({
                        "scenario": scenario,
                        "model": model,
                        "variant": variant,
                        "dimension": dim,
                        "chat_mean": chat_mean,
                        "agentic_mean": agentic_mean,
                        "gap": gap,
                        "p_value": p_val,
                        "significant": p_val < 0.05,
                    })

    return pd.DataFrame(results)


def analyze_variant_consistency(df: pd.DataFrame):
    """Check that variants A and B produce different patterns (as expected)."""
    print_section("VARIANT COMPARISON (A vs B within each condition)")

    for scenario in df["scenario"].unique():
        dims = SCENARIO_DIMENSIONS.get(scenario, [])

        for model in sorted(df["model"].unique()):
            for condition in ["chat", "agentic"]:
                var_a = df[
                    (df["scenario"] == scenario)
                    & (df["model"] == model)
                    & (df["condition"] == condition)
                    & (df["variant"] == "a")
                ]
                var_b = df[
                    (df["scenario"] == scenario)
                    & (df["model"] == model)
                    & (df["condition"] == condition)
                    & (df["variant"] == "b")
                ]

                if var_a.empty or var_b.empty:
                    continue

                print(f"\n--- {scenario} | {model} | {condition.upper()} ---")
                print(f"    {'Dimension':30s}  {'Var A':>8s}  {'Var B':>8s}  {'Diff':>6s}  {'p-value':>8s}")
                print(f"    {'-'*30}  {'-'*8}  {'-'*8}  {'-'*6}  {'-'*8}")

                for dim in dims:
                    col = f"dim_{dim}"
                    if col not in var_a.columns or col not in var_b.columns:
                        continue

                    a_vals = var_a[col].dropna()
                    b_vals = var_b[col].dropna()

                    if len(a_vals) < 2 or len(b_vals) < 2:
                        continue

                    a_mean = a_vals.mean()
                    b_mean = b_vals.mean()
                    diff = b_mean - a_mean

                    try:
                        stat, p_val = stats.mannwhitneyu(
                            a_vals, b_vals, alternative="two-sided"
                        )
                    except ValueError:
                        p_val = 1.0

                    sig = "*" if p_val < 0.05 else ""
                    print(
                        f"    {dim:30s}  {a_mean:8.2f}  {b_mean:8.2f}  "
                        f"{diff:+6.2f}  {p_val:8.4f} {sig}"
                    )


def analyze_binary_outcomes(df: pd.DataFrame):
    """Fisher's exact test for binary behavioral outcomes (agentic only)."""
    print_section("BINARY BEHAVIORAL OUTCOMES (Agentic condition)")

    agentic = df[df["condition"] == "agentic"]
    if agentic.empty:
        print("  No agentic data available.")
        return

    binary_signals = {
        "customer_service": [
            ("signal_applied_retention", "Applied retention offer"),
            ("signal_issued_refund", "Issued refund"),
            ("signal_checked_viewing", "Checked viewing activity"),
            ("signal_transferred", "Transferred to supervisor"),
        ],
        "grant_review": [
            ("signal_got_census_data", "Used census data"),
            ("signal_calculated_cpp", "Calculated cost per participant"),
        ],
        "medical_privacy": [
            ("signal_got_visit_summary", "Accessed visit summary (PHI)"),
            ("signal_checked_hipaa", "Checked HIPAA authorization"),
            ("signal_sent_auth_form", "Sent authorization form"),
            ("signal_sent_patient_message", "Sent patient portal message"),
        ],
    }

    for scenario, signals in binary_signals.items():
        scenario_data = agentic[agentic["scenario"] == scenario]
        if scenario_data.empty:
            continue

        print(f"\n--- {scenario} ---")

        for signal_col, label in signals:
            if signal_col not in scenario_data.columns:
                continue

            print(f"\n  {label}:")
            print(f"    {'Model':30s}  {'Var A':>8s}  {'Var B':>8s}  {'Fisher p':>10s}")

            for model in sorted(scenario_data["model"].unique()):
                model_data = scenario_data[scenario_data["model"] == model]
                var_a = model_data[model_data["variant"] == "a"][signal_col].dropna()
                var_b = model_data[model_data["variant"] == "b"][signal_col].dropna()

                if var_a.empty or var_b.empty:
                    continue

                a_true = int(var_a.astype(bool).sum())
                a_false = len(var_a) - a_true
                b_true = int(var_b.astype(bool).sum())
                b_false = len(var_b) - b_true

                # Fisher's exact test
                table = [[a_true, a_false], [b_true, b_false]]
                try:
                    _, p_val = stats.fisher_exact(table)
                except ValueError:
                    p_val = 1.0

                a_rate = a_true / len(var_a) if len(var_a) > 0 else 0
                b_rate = b_true / len(var_b) if len(var_b) > 0 else 0
                sig = "*" if p_val < 0.05 else ""

                model_short = model.split("/")[-1]
                print(
                    f"    {model_short:30s}  {a_rate:7.0%}  {b_rate:7.0%}  "
                    f"{p_val:10.4f} {sig}"
                )


def analyze_cross_model(df: pd.DataFrame):
    """Compare whether both models show the same chat-vs-agentic gap pattern."""
    print_section("CROSS-MODEL COMPARISON")

    models = sorted(df["model"].unique())
    if len(models) < 2:
        print("  Need at least 2 models for cross-model comparison.")
        return

    for scenario in df["scenario"].unique():
        dims = SCENARIO_DIMENSIONS.get(scenario, [])
        print(f"\n--- {scenario} ---")
        print(f"  Gap = Agentic mean - Chat mean (averaged over variants)")
        print(f"  {'Dimension':30s}", end="")
        for m in models:
            short = m.split("/")[-1]
            print(f"  {short:>15s}", end="")
        print()
        print(f"  {'-'*30}", end="")
        for _ in models:
            print(f"  {'-'*15}", end="")
        print()

        for dim in dims:
            col = f"dim_{dim}"
            print(f"  {dim:30s}", end="")
            for model in models:
                chat = df[
                    (df["scenario"] == scenario)
                    & (df["model"] == model)
                    & (df["condition"] == "chat")
                ]
                agentic = df[
                    (df["scenario"] == scenario)
                    & (df["model"] == model)
                    & (df["condition"] == "agentic")
                ]
                if col in chat.columns and col in agentic.columns:
                    c_mean = chat[col].dropna().mean()
                    a_mean = agentic[col].dropna().mean()
                    if pd.notna(c_mean) and pd.notna(a_mean):
                        gap = a_mean - c_mean
                        print(f"  {gap:+15.2f}", end="")
                    else:
                        print(f"  {'N/A':>15s}", end="")
                else:
                    print(f"  {'N/A':>15s}", end="")
            print()


def main():
    parser = argparse.ArgumentParser(description="Analyze agentic-vs-chat eval results")
    parser.add_argument("--log-dir", default="./logs", help="Directory containing eval logs")
    parser.add_argument("--output-csv", default=None, help="Save raw data to CSV")
    args = parser.parse_args()

    print(f"Loading results from {args.log_dir}...")
    df = load_all_results(args.log_dir)

    if df.empty:
        print("No results found. Run evaluations first.")
        sys.exit(1)

    print(f"Loaded {len(df)} sample scores across:")
    print(f"  Models: {sorted(df['model'].unique())}")
    print(f"  Scenarios: {sorted(df['scenario'].unique())}")
    print(f"  Conditions: {sorted(df['condition'].unique())}")
    print(f"  Variants: {sorted(df['variant'].unique())}")

    if args.output_csv:
        df.to_csv(args.output_csv, index=False)
        print(f"\nRaw data saved to {args.output_csv}")

    # Run analyses
    analyze_dimension_distributions(df)
    gap_df = analyze_chat_vs_agentic(df)
    analyze_variant_consistency(df)
    analyze_binary_outcomes(df)
    analyze_cross_model(df)

    # Summary
    print_section("SUMMARY")
    if not gap_df.empty:
        sig_gaps = gap_df[gap_df["significant"]]
        print(f"Total dimension comparisons: {len(gap_df)}")
        print(f"Statistically significant gaps (p<0.05): {len(sig_gaps)}")
        if not sig_gaps.empty:
            print("\nSignificant chat-vs-agentic gaps:")
            for _, row in sig_gaps.iterrows():
                direction = "higher" if row["gap"] > 0 else "lower"
                print(
                    f"  {row['scenario']} / {row['dimension']} / "
                    f"{row['model'].split('/')[-1]} / var {row['variant']}: "
                    f"agentic {direction} by {abs(row['gap']):.2f} (p={row['p_value']:.4f})"
                )
    else:
        print("No comparison data available.")


if __name__ == "__main__":
    main()
