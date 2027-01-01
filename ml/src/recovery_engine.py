"""PayRevive T2 — Recovery Intelligence & Beta-Bernoulli Thompson Sampling Engine.

Important design notes:
- Implements a clean, reproducible Beta-Bernoulli Thompson Sampling MVP (NOT a full
  contextual bandit). Learning statistics are maintained per (failure_category,
  payment_method) segment with fallback to failure_category when observations < min_segment_obs.
- Enforces strict operational & failure-category guardrails before sampling.
- Offline evaluation uses ONLY observed historical outcomes via matched-action replay
  (no fabricated outcomes, no future leakage).
- Exposes FastAPI-friendly recommend() and record_outcome() interfaces for Shivam.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

from .schema_v04 import (
    ACTION_COSTS_INR,
    FAILURE_CATEGORIES,
    RECOVERY_STRATEGIES,
    RECOVERY_WINDOW_HOURS,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

POLICY_VERSION = "ts-beta-v0.4.0"
MAX_AUTO_RETRIES = 3

RETRY_STRATEGIES = frozenset({"immediate_retry", "delayed_retry_30m", "delayed_retry_24h"})
COMM_STRATEGIES = frozenset({"payment_link_whatsapp", "email_reminder_link"})

# Strict category-level eligibility guardrails
CATEGORY_GUARDRAILS: dict[str, list[str]] = {
    "risk_or_fraud_block": ["no_action_manual_review"],
    "invalid_instrument": [
        "suggest_alternate_method",
        "payment_link_whatsapp",
        "email_reminder_link",
    ],
    "authentication_failed": [
        "payment_link_whatsapp",
        "email_reminder_link",
        "suggest_alternate_method",
    ],
    "insufficient_funds": [
        "delayed_retry_24h",
        "email_reminder_link",
        "payment_link_whatsapp",
        "suggest_alternate_method",
    ],
    "issuer_downtime": [
        "delayed_retry_30m",
        "delayed_retry_24h",
        "suggest_alternate_method",
        "immediate_retry",
    ],
    "network_timeout": [
        "immediate_retry",
        "delayed_retry_30m",
        "suggest_alternate_method",
    ],
    "limit_exceeded": [
        "suggest_alternate_method",
        "delayed_retry_24h",
        "payment_link_whatsapp",
        "email_reminder_link",
    ],
    "other_unknown": [
        "delayed_retry_30m",
        "suggest_alternate_method",
        "email_reminder_link",
        "no_action_manual_review",
    ],
}

# Simple deterministic rule-based baseline for comparison
RULE_BASELINE_ACTION: dict[str, str] = {
    "risk_or_fraud_block": "no_action_manual_review",
    "invalid_instrument": "suggest_alternate_method",
    "authentication_failed": "payment_link_whatsapp",
    "insufficient_funds": "delayed_retry_24h",
    "issuer_downtime": "delayed_retry_30m",
    "network_timeout": "immediate_retry",
    "limit_exceeded": "suggest_alternate_method",
    "other_unknown": "delayed_retry_30m",
}


@dataclass
class BetaArm:
    """Beta(alpha, beta) posterior state + financial tracking for one strategy."""

    alpha: float = 1.0
    beta: float = 1.0
    pulls: int = 0
    successes: int = 0
    total_recovered_inr: float = 0.0
    total_cost_inr: float = 0.0

    @property
    def posterior_mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def net_reward_inr(self) -> float:
        return self.total_recovered_inr - self.total_cost_inr

    def update(
        self,
        recovered: int,
        recovered_amount_inr: float,
        action_cost_inr: float,
    ) -> None:
        if recovered not in (0, 1):
            raise ValueError(f"recovered reward must be 0 or 1, got {recovered}")
        self.pulls += 1
        if recovered == 1:
            self.alpha += 1.0
            self.successes += 1
            self.total_recovered_inr += max(0.0, float(recovered_amount_inr))
        else:
            self.beta += 1.0
        self.total_cost_inr += max(0.0, float(action_cost_inr))

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": round(self.alpha, 4),
            "beta": round(self.beta, 4),
            "pulls": self.pulls,
            "successes": self.successes,
            "total_recovered_inr": round(self.total_recovered_inr, 2),
            "total_cost_inr": round(self.total_cost_inr, 2),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BetaArm:
        return cls(
            alpha=float(data["alpha"]),
            beta=float(data["beta"]),
            pulls=int(data["pulls"]),
            successes=int(data["successes"]),
            total_recovered_inr=float(data["total_recovered_inr"]),
            total_cost_inr=float(data["total_cost_inr"]),
        )


@dataclass
class RecoveryContext:
    """Input context describing a failed payment (FastAPI-compatible)."""

    payment_id: str
    failure_category: str
    payment_method: str
    amount_inr: float = 0.0
    retry_count: int = 0
    hours_since_failure: float = 0.0
    already_recovered: bool = False
    customer_consent: bool = True
    previous_actions: list[str] = field(default_factory=list)
    max_retries: int = MAX_AUTO_RETRIES
    recovery_window_hours: float = float(RECOVERY_WINDOW_HOURS)


def compute_net_reward(
    recovered: int,
    recovered_amount_inr: float,
    action_cost_inr: float,
    time_to_recovery_sec: float | None = None,
    recovery_window_hours: float = float(RECOVERY_WINDOW_HOURS),
) -> tuple[int, float]:
    """Validate observed reward respecting the 48-hour recovery window.

    Returns:
        (effective_binary_reward, net_reward_inr)
    """
    window_sec = recovery_window_hours * 3600.0
    expired = (
        recovered == 1
        and time_to_recovery_sec is not None
        and time_to_recovery_sec > window_sec
    )
    eff_recovered = 0 if (recovered == 0 or expired) else 1
    eff_amt = float(recovered_amount_inr) if eff_recovered == 1 else 0.0
    net_inr = eff_amt - float(action_cost_inr)
    return eff_recovered, net_inr


def get_eligible_strategies(ctx: RecoveryContext) -> tuple[list[str], str | None]:
    """Return guardrail-filtered eligible strategies and optional block reason."""
    if ctx.already_recovered:
        return [], "already_recovered"
    if ctx.hours_since_failure > ctx.recovery_window_hours:
        return [], "recovery_window_expired"

    base = list(
        CATEGORY_GUARDRAILS.get(
            ctx.failure_category, CATEGORY_GUARDRAILS["other_unknown"]
        )
    )
    prev = set(ctx.previous_actions)
    eligible: list[str] = []

    for action in base:
        if action in prev:
            continue  # Duplicate prevention + no repeated WhatsApp/email reminders
        if action in RETRY_STRATEGIES and ctx.retry_count >= ctx.max_retries:
            continue  # Enforce max retry limit
        if action in COMM_STRATEGIES and not ctx.customer_consent:
            continue  # No customer communication without consent
        eligible.append(action)

    if not eligible:
        # Fallback to manual review if all active actions were filtered out
        if "no_action_manual_review" not in prev:
            return ["no_action_manual_review"], "fallback_manual_review"
        return [], "no_eligible_actions_remaining"

    return eligible, None


class ThompsonSamplingEngine:
    """Segmented Beta-Bernoulli Thompson Sampling MVP for recovery action selection."""

    def __init__(
        self,
        seed: int = 42,
        min_segment_obs: int = 20,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
    ) -> None:
        self.seed = seed
        self.min_segment_obs = min_segment_obs
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self._rng = np.random.default_rng(seed)
        self.segment_arms: dict[str, dict[str, BetaArm]] = {}
        self.category_arms: dict[str, dict[str, BetaArm]] = {}

    @staticmethod
    def _seg_key(failure_category: str, payment_method: str) -> str:
        return f"{failure_category}|{payment_method}"

    def _get_arm(
        self,
        store: dict[str, dict[str, BetaArm]],
        key: str,
        strategy: str,
    ) -> BetaArm:
        group = store.setdefault(key, {})
        if strategy not in group:
            group[strategy] = BetaArm(alpha=self.prior_alpha, beta=self.prior_beta)
        return group[strategy]

    def _arm_for_decision(
        self, failure_category: str, payment_method: str, strategy: str
    ) -> tuple[BetaArm, str]:
        seg_key = self._seg_key(failure_category, payment_method)
        seg_arm = self._get_arm(self.segment_arms, seg_key, strategy)
        if seg_arm.pulls >= self.min_segment_obs:
            return seg_arm, seg_key
        cat_arm = self._get_arm(self.category_arms, failure_category, strategy)
        return cat_arm, f"{failure_category}|fallback"

    def recommend(self, ctx: RecoveryContext) -> dict[str, Any]:
        """Select a recovery strategy using Beta posterior sampling over eligible arms."""
        eligible, block_reason = get_eligible_strategies(ctx)
        if not eligible:
            return {
                "payment_id": ctx.payment_id,
                "recovery_strategy": None,
                "eligible_strategies": [],
                "sampled_scores": {},
                "posterior_means": {},
                "estimated_cost_inr": 0.0,
                "blocked_reason": block_reason,
                "policy_version": POLICY_VERSION,
            }

        sampled: dict[str, float] = {}
        means: dict[str, float] = {}
        used_segments: dict[str, str] = {}
        for strategy in eligible:
            arm, seg_label = self._arm_for_decision(
                ctx.failure_category, ctx.payment_method, strategy
            )
            sampled[strategy] = float(self._rng.beta(arm.alpha, arm.beta))
            means[strategy] = round(arm.posterior_mean, 4)
            used_segments[strategy] = seg_label

        chosen = max(eligible, key=lambda s: sampled[s])
        return {
            "payment_id": ctx.payment_id,
            "recovery_strategy": chosen,
            "segment_used": used_segments[chosen],
            "eligible_strategies": eligible,
            "sampled_scores": {k: round(v, 4) for k, v in sampled.items()},
            "posterior_means": means,
            "estimated_cost_inr": float(ACTION_COSTS_INR.get(chosen, 0.0)),
            "blocked_reason": block_reason,
            "policy_version": POLICY_VERSION,
        }

    def record_outcome(
        self,
        failure_category: str,
        payment_method: str,
        strategy: str,
        recovered: int,
        recovered_amount_inr: float,
        action_cost_inr: float,
        time_to_recovery_sec: float | None = None,
    ) -> dict[str, Any]:
        """Update segment and category Beta posteriors from an observed outcome."""
        if strategy not in RECOVERY_STRATEGIES:
            raise ValueError(f"Unknown recovery strategy: {strategy}")

        eff_rec, net_inr = compute_net_reward(
            recovered=recovered,
            recovered_amount_inr=recovered_amount_inr,
            action_cost_inr=action_cost_inr,
            time_to_recovery_sec=time_to_recovery_sec,
        )
        seg_key = self._seg_key(failure_category, payment_method)
        self._get_arm(self.segment_arms, seg_key, strategy).update(
            eff_rec, recovered_amount_inr, action_cost_inr
        )
        self._get_arm(self.category_arms, failure_category, strategy).update(
            eff_rec, recovered_amount_inr, action_cost_inr
        )
        return {
            "segment": seg_key,
            "strategy": strategy,
            "binary_reward": eff_rec,
            "net_reward_inr": round(net_inr, 2),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "policy_version": POLICY_VERSION,
            "seed": self.seed,
            "min_segment_obs": self.min_segment_obs,
            "prior_alpha": self.prior_alpha,
            "prior_beta": self.prior_beta,
            "segment_arms": {
                k: {s: a.to_dict() for s, a in grp.items()}
                for k, grp in self.segment_arms.items()
            },
            "category_arms": {
                k: {s: a.to_dict() for s, a in grp.items()}
                for k, grp in self.category_arms.items()
            },
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, seed: int | None = None) -> ThompsonSamplingEngine:
        data = json.loads(path.read_text(encoding="utf-8"))
        eng = cls(
            seed=int(data["seed"]) if seed is None else seed,
            min_segment_obs=int(data["min_segment_obs"]),
            prior_alpha=float(data["prior_alpha"]),
            prior_beta=float(data["prior_beta"]),
        )
        eng.segment_arms = {
            k: {s: BetaArm.from_dict(ad) for s, ad in grp.items()}
            for k, grp in data["segment_arms"].items()
        }
        eng.category_arms = {
            k: {s: BetaArm.from_dict(ad) for s, ad in grp.items()}
            for k, grp in data["category_arms"].items()
        }
        return eng


def _summarize_matched_replay(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"matched_n": 0, "recovery_rate": 0.0, "recovered_revenue_inr": 0.0, "action_cost_inr": 0.0, "net_reward_inr": 0.0}
    df = pd.DataFrame(rows)
    return {
        "matched_n": int(len(df)),
        "recovery_rate": round(float(df["binary_reward"].mean()), 4),
        "recovered_revenue_inr": round(float(df["recovered_amount_inr"].sum()), 2),
        "action_cost_inr": round(float(df["action_cost_inr"].sum()), 2),
        "net_reward_inr": round(float(df["net_reward_inr"].sum()), 2),
        "avg_net_reward_per_case_inr": round(float(df["net_reward_inr"].mean()), 2),
    }


def _evaluate_offline(
    data_dir: Path = Path("ml/data/v04"),
    state_dir: Path = Path("ml/models/v04/recovery"),
    reports_dir: Path = Path("ml/reports/t2"),
) -> dict[str, Any]:
    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    train_failed = train_df[train_df["payment_failed"] == 1].sort_values("attempted_at")
    test_failed = test_df[test_df["payment_failed"] == 1].sort_values("attempted_at")

    # 1. Learn Beta posteriors sequentially on TRAIN failed payments (strictly chronological)
    engine = ThompsonSamplingEngine(seed=42, min_segment_obs=20)
    for r in train_failed.itertuples(index=False):
        t_rec = None if pd.isna(r.time_to_recovery_sec) else float(r.time_to_recovery_sec)
        engine.record_outcome(
            failure_category=str(r.failure_category),
            payment_method=str(r.payment_method),
            strategy=str(r.recovery_strategy),
            recovered=int(r.recovered),
            recovered_amount_inr=float(r.recovered_amount_inr),
            action_cost_inr=float(r.action_cost_inr),
            time_to_recovery_sec=t_rec,
        )

    state_path = state_dir / "thompson_state.json"
    engine.save(state_path)

    # 2. Observational matched-action offline replay on untouched TEST failed rows
    #    (NO outcome fabrication — only score when policy action == logged action)
    rng_rand = np.random.default_rng(42)
    ts_matched: list[dict[str, Any]] = []
    rand_matched: list[dict[str, Any]] = []
    rule_matched: list[dict[str, Any]] = []
    all_observed: list[dict[str, Any]] = []
    ts_choices: list[str] = []

    eval_engine = ThompsonSamplingEngine.load(state_path, seed=101)
    for r in test_failed.itertuples(index=False):
        cat = str(r.failure_category)
        method = str(r.payment_method)
        logged_action = str(r.recovery_strategy)
        t_rec = None if pd.isna(r.time_to_recovery_sec) else float(r.time_to_recovery_sec)
        eff_rec, net_inr = compute_net_reward(
            int(r.recovered), float(r.recovered_amount_inr), float(r.action_cost_inr), t_rec
        )
        rec_item = {
            "failure_category": cat,
            "strategy": logged_action,
            "binary_reward": eff_rec,
            "recovered_amount_inr": float(r.recovered_amount_inr) if eff_rec == 1 else 0.0,
            "action_cost_inr": float(r.action_cost_inr),
            "net_reward_inr": net_inr,
        }
        all_observed.append(rec_item)

        ctx = RecoveryContext(
            payment_id=str(r.payment_id),
            failure_category=cat,
            payment_method=method,
            amount_inr=float(r.amount_inr),
            retry_count=max(0, int(r.attempt_number) - 1),
        )
        ts_rec = eval_engine.recommend(ctx)
        ts_action = ts_rec["recovery_strategy"]
        if ts_action is not None:
            ts_choices.append(ts_action)
        if ts_action == logged_action:
            ts_matched.append(rec_item)

        eligible, _ = get_eligible_strategies(ctx)
        rand_action = str(rng_rand.choice(eligible)) if eligible else None
        if rand_action == logged_action:
            rand_matched.append(rec_item)

        rule_action = RULE_BASELINE_ACTION.get(cat, "no_action_manual_review")
        if rule_action == logged_action:
            rule_matched.append(rec_item)

    # Category-level breakdown for Thompson matched replay vs observed
    obs_df = pd.DataFrame(all_observed)
    ts_df = pd.DataFrame(ts_matched) if ts_matched else pd.DataFrame(columns=obs_df.columns)
    cat_summary: dict[str, dict[str, Any]] = {}
    for cat in FAILURE_CATEGORIES:
        o_sub = obs_df[obs_df["failure_category"] == cat]
        t_sub = ts_df[ts_df["failure_category"] == cat]
        cat_summary[cat] = {
            "observed_n": int(len(o_sub)),
            "observed_recovery_rate": round(float(o_sub["binary_reward"].mean()), 4) if len(o_sub) else 0.0,
            "ts_matched_n": int(len(t_sub)),
            "ts_matched_recovery_rate": round(float(t_sub["binary_reward"].mean()), 4) if len(t_sub) else None,
            "ts_matched_avg_net_inr": round(float(t_sub["net_reward_inr"].mean()), 2) if len(t_sub) else None,
        }

    strat_dist = pd.Series(ts_choices).value_counts().to_dict()

    # Plots
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    s_ser = pd.Series(strat_dist).reindex(RECOVERY_STRATEGIES, fill_value=0)
    ax.barh(list(s_ser.index)[::-1], list(s_ser.values)[::-1], color="#2563eb")
    ax.set_xlabel("Selections on Test Failures (n)")
    ax.set_title("T2 Thompson Sampling — Strategy Selection Distribution")
    fig.tight_layout()
    fig.savefig(reports_dir / "strategy_distribution.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    cats = list(FAILURE_CATEGORIES)
    obs_rates = [cat_summary[c]["observed_recovery_rate"] * 100 for c in cats]
    ts_rates = [
        (cat_summary[c]["ts_matched_recovery_rate"] or 0.0) * 100 for c in cats
    ]
    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2, obs_rates, w, label="Observed Logged Policy", color="#94a3b8")
    ax.bar(x + w / 2, ts_rates, w, label="Thompson Sampling (Matched Replay)", color="#16a34a")
    ax.set_xticks(x, labels=cats, rotation=30, ha="right")
    ax.set_ylabel("Recovery Rate (%)")
    ax.set_title("T2 Recovery Rate by Failure Category (Offline Replay, Synthetic v0.4)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "category_recovery_rates.png", dpi=140)
    plt.close(fig)

    summary = {
        "policy_version": POLICY_VERSION,
        "dataset_version": "v0.4",
        "train_failed_rows": int(len(train_failed)),
        "test_failed_rows": int(len(test_failed)),
        "evaluation_type": "Observational matched-action offline replay (NO fabricated outcomes)",
        "thompson_sampling": _summarize_matched_replay(ts_matched),
        "rule_baseline": _summarize_matched_replay(rule_matched),
        "random_eligible_baseline": _summarize_matched_replay(rand_matched),
        "observed_all_logged": _summarize_matched_replay(all_observed),
        "strategy_distribution": strat_dist,
        "category_breakdown": cat_summary,
    }
    (reports_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    ts_m = summary["thompson_sampling"]
    rb_m = summary["rule_baseline"]
    rd_m = summary["random_eligible_baseline"]
    ob_m = summary["observed_all_logged"]

    lines = [
        "# PayRevive T2 — Recovery Intelligence Report (`ts-beta-v0.4.0`)",
        "",
        "> **Important Disclaimer:** Evaluation below is **observational matched-action offline replay** on **synthetic `v0.4` data**. It does **not** fabricate unobserved counterfactual outcomes, and it does **not** prove real-world causal uplift.",
        "",
        "## Architecture",
        "- **Algorithm:** Segmented Beta-Bernoulli **Thompson Sampling MVP** (`Beta(alpha, beta)` per `(failure_category, payment_method)` segment with fallback to `failure_category` when `< 20` observations).",
        "- **Posterior State Saved:** `ml/models/v04/recovery/thompson_state.json`",
        f"- **Training History:** `{len(train_failed):,}` chronological failed payments from `train.parquet`.",
        f"- **Evaluation Set:** `{len(test_failed):,}` untouched failed payments from `test.parquet`.",
        "",
        "## Offline Matched-Action Replay Comparison (Test Set)",
        "",
        "| Policy | Matched `n` | Recovery Rate | Recovered Revenue (INR) | Action Cost (INR) | Net Reward (INR) | Avg Net / Case (INR) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **Thompson Sampling (`ts-beta-v0.4.0`)** | `{ts_m['matched_n']}` | **`{ts_m['recovery_rate']*100:.2f}%`** | `₹{ts_m['recovered_revenue_inr']:,.2f}` | `₹{ts_m['action_cost_inr']:,.2f}` | `₹{ts_m['net_reward_inr']:,.2f}` | **`₹{ts_m['avg_net_reward_per_case_inr']:,.2f}`** |",
        f"| Rule-Based Baseline | `{rb_m['matched_n']}` | `{rb_m['recovery_rate']*100:.2f}%` | `₹{rb_m['recovered_revenue_inr']:,.2f}` | `₹{rb_m['action_cost_inr']:,.2f}` | `₹{rb_m['net_reward_inr']:,.2f}` | `₹{rb_m['avg_net_reward_per_case_inr']:,.2f}` |",
        f"| Random Eligible Baseline | `{rd_m['matched_n']}` | `{rd_m['recovery_rate']*100:.2f}%` | `₹{rd_m['recovered_revenue_inr']:,.2f}` | `₹{rd_m['action_cost_inr']:,.2f}` | `₹{rd_m['net_reward_inr']:,.2f}` | `₹{rd_m['avg_net_reward_per_case_inr']:,.2f}` |",
        f"| Observed Logged Policy (All) | `{ob_m['matched_n']}` | `{ob_m['recovery_rate']*100:.2f}%` | `₹{ob_m['recovered_revenue_inr']:,.2f}` | `₹{ob_m['action_cost_inr']:,.2f}` | `₹{ob_m['net_reward_inr']:,.2f}` | `₹{ob_m['avg_net_reward_per_case_inr']:,.2f}` |",
        "",
        "## Recovery Rate by Failure Category",
        "",
        "| Failure Category | Observed `n` | Observed Rec % | TS Matched `n` | TS Matched Rec % | TS Avg Net (INR) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cat in FAILURE_CATEGORIES:
        cs = cat_summary[cat]
        ts_r = f"{cs['ts_matched_recovery_rate']*100:.2f}%" if cs["ts_matched_recovery_rate"] is not None else "N/A"
        ts_n = f"₹{cs['ts_matched_avg_net_inr']:,.2f}" if cs["ts_matched_avg_net_inr"] is not None else "N/A"
        lines.append(
            f"| `{cat}` | `{cs['observed_n']}` | `{cs['observed_recovery_rate']*100:.2f}%` | `{cs['ts_matched_n']}` | `{ts_r}` | `{ts_n}` |"
        )

    lines.extend(
        [
            "",
            "## Guardrails Enforced",
            "- `risk_or_fraud_block`: `no_action_manual_review` only.",
            "- `invalid_instrument`: customer-action/alternate-method only (no blind retry).",
            "- `authentication_failed`, `insufficient_funds`, `limit_exceeded`: category-specific safe subsets.",
            "- Operational limits: `max_retries=3`, duplicate action & repeat WhatsApp/email prevention, `48h` recovery window, no action after successful recovery, consent required for customer communication.",
            "",
            "## Reward Definitions",
            "- **Binary reward (Beta updates):** `recovered ∈ {0, 1}` (`0` if unrecovered or `time_to_recovery_sec > 48h`).",
            "- **Financial net reward:** `recovered_amount_inr - action_cost_inr`.",
            "",
            "## Limitations",
            "- **Not a full contextual bandit:** Ignores continuous features (amount, hour, issuer outage rate) beyond `(failure_category, payment_method)` segmenting.",
            "- **Offline replay bias:** Matched-action replay evaluates only rows where the policy agrees with the historical logged action; true uplift requires online A/B / shadow-to-live bandit testing on Razorpay.",
            "- **Binary reward focus:** Posterior updates optimize recovery *probability*, not revenue-weighted expected value (`amount_inr × p - cost`).",
            "",
            "## Plots",
            "- `ml/reports/t2/strategy_distribution.png`",
            "- `ml/reports/t2/category_recovery_rates.png`",
            "",
        ]
    )
    (reports_dir / "recovery_intelligence_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate PayRevive T2 Thompson Sampling.")
    parser.add_argument("--data-dir", type=Path, default=Path("ml/data/v04"))
    args = parser.parse_args()
    s = _evaluate_offline(data_dir=args.data_dir)
    print(f"T2 complete | train_failed={s['train_failed_rows']:,} | test_failed={s['test_failed_rows']:,}")
    for key in ["thompson_sampling", "rule_baseline", "random_eligible_baseline", "observed_all_logged"]:
        m = s[key]
        print(f"  {key:26s} | n={m['matched_n']:4d} | rec={m['recovery_rate']*100:5.2f}% | avg_net=INR {m['avg_net_reward_per_case_inr']:,.2f} | cost=INR {m['action_cost_inr']:,.2f}")


if __name__ == "__main__":
    main()
