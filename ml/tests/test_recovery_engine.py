"""Automated tests for PayRevive T2 Thompson Sampling & recovery guardrails."""

from __future__ import annotations

from pathlib import Path

from ml.src.recovery_engine import (
    RETRY_STRATEGIES,
    BetaArm,
    RecoveryContext,
    ThompsonSamplingEngine,
    compute_net_reward,
    get_eligible_strategies,
)


def test_beta_arm_init_and_update() -> None:
    arm = BetaArm()
    assert arm.alpha == 1.0 and arm.beta == 1.0 and arm.pulls == 0
    arm.update(recovered=1, recovered_amount_inr=1000.0, action_cost_inr=1.80)
    assert arm.alpha == 2.0 and arm.beta == 1.0 and arm.pulls == 1
    assert arm.net_reward_inr == 998.20
    arm.update(recovered=0, recovered_amount_inr=0.0, action_cost_inr=0.25)
    assert arm.alpha == 2.0 and arm.beta == 2.0 and arm.pulls == 2


def test_reproducibility_and_persistence(tmp_path: Path) -> None:
    e1 = ThompsonSamplingEngine(seed=123, min_segment_obs=1)
    e2 = ThompsonSamplingEngine(seed=123, min_segment_obs=1)
    ctx = RecoveryContext("p1", "issuer_downtime", "upi", amount_inr=500.0)
    assert e1.recommend(ctx)["recovery_strategy"] == e2.recommend(ctx)["recovery_strategy"]

    e1.record_outcome("issuer_downtime", "upi", "delayed_retry_30m", 1, 500.0, 0.25, 1800)
    save_path = tmp_path / "ts_state.json"
    e1.save(save_path)
    loaded = ThompsonSamplingEngine.load(save_path, seed=123)
    arm = loaded.segment_arms["issuer_downtime|upi"]["delayed_retry_30m"]
    assert arm.alpha == 2.0 and arm.pulls == 1


def test_guardrails_categories_and_operational_limits() -> None:
    # risk_or_fraud_block -> manual review only
    elig, _ = get_eligible_strategies(RecoveryContext("p", "risk_or_fraud_block", "card"))
    assert elig == ["no_action_manual_review"]

    # invalid_instrument -> never blind retry
    elig, _ = get_eligible_strategies(RecoveryContext("p", "invalid_instrument", "card"))
    assert not (set(elig) & RETRY_STRATEGIES)

    # Max retry limit removes retry strategies
    elig, _ = get_eligible_strategies(RecoveryContext("p", "network_timeout", "upi", retry_count=3))
    assert not (set(elig) & RETRY_STRATEGIES)

    # Duplicate action & repeat WhatsApp/email prevention
    elig, _ = get_eligible_strategies(
        RecoveryContext(
            "p",
            "authentication_failed",
            "card",
            previous_actions=["payment_link_whatsapp", "email_reminder_link"],
        )
    )
    assert elig == ["suggest_alternate_method"]

    # No customer communication without consent
    elig, _ = get_eligible_strategies(
        RecoveryContext("p", "authentication_failed", "card", customer_consent=False)
    )
    assert "payment_link_whatsapp" not in elig and "email_reminder_link" not in elig

    # Recovery window 48h & no action after successful recovery
    elig, reason = get_eligible_strategies(
        RecoveryContext("p", "network_timeout", "upi", hours_since_failure=49.0)
    )
    assert elig == [] and reason == "recovery_window_expired"

    elig, reason = get_eligible_strategies(
        RecoveryContext("p", "network_timeout", "upi", already_recovered=True)
    )
    assert elig == [] and reason == "already_recovered"


def test_expired_reward_treated_as_zero() -> None:
    rec, net = compute_net_reward(1, 1000.0, 0.50, time_to_recovery_sec=49 * 3600)
    assert rec == 0 and net == -0.50


def test_saved_t2_state_and_unseen_inference() -> None:
    state_path = Path("ml/models/v04/recovery/thompson_state.json")
    assert state_path.exists()
    eng = ThompsonSamplingEngine.load(state_path, seed=7)
    out = eng.recommend(RecoveryContext("pay_unseen", "insufficient_funds", "upi", amount_inr=1200.0))
    assert out["recovery_strategy"] in ["delayed_retry_24h", "email_reminder_link", "payment_link_whatsapp", "suggest_alternate_method"]
    assert Path("ml/reports/t2/recovery_intelligence_report.md").exists()
