from config.agent_config import MODELS, TOKEN_BUDGETS
from config.llm_client import complete
from layers.layer2_intel.prompts import RATIONALE_SYSTEM_PROMPT


def template_rationale(
    account: dict,
    prediction: dict,
    intel: dict,
    recommended_action: str,
    segment: str = None,
) -> str:
    """
    Deterministic rationale — no LLM call. Used for accounts below the worklist
    cutoff (and as the fallback inside generate_rationale on API failure).
    """
    commitment = intel.get('commitment_type', 'UNKNOWN') if intel else 'UNKNOWN'
    dpd = account.get('days_past_due', 'unknown')
    tier = prediction.get('risk_tier', 'UNKNOWN')
    seg_part = f" In the {segment} segment," if segment else ""
    return (
        f"Account is {tier} risk with {dpd} days past due.{seg_part} "
        f"based on recent interaction signals ({commitment}), "
        f"{recommended_action} is the recommended next step."
    )


def generate_rationale(
    account: dict,
    prediction: dict,
    intel: dict,
    recommended_action: str,
    segment: str = None,
) -> str:
    """
    Generate a plain-English 2-sentence rationale for the top recommended action,
    weaving in the strategic segment. Called once per top-N account per run.
    Bounded to 300 tokens max. Returns a template fallback on API failure — never raises.
    """
    commitment = intel.get('commitment_type', 'UNKNOWN') if intel else 'UNKNOWN'
    trajectory = intel.get('sentiment_trajectory', 'UNKNOWN') if intel else 'UNKNOWN'
    avoidance = intel.get('contact_avoidance_score', 'N/A') if intel else 'N/A'
    dpd = account.get('days_past_due', 'unknown')
    tier = prediction.get('risk_tier', 'UNKNOWN')
    balance = account.get('outstanding_balance', 'unknown')

    user_content = (
        f"Strategic segment: {segment or 'unsegmented'}. "
        f"Account profile: {tier} risk tier, {dpd} days past due, "
        f"balance £{balance}. "
        f"Most recent call: commitment type={commitment}, "
        f"sentiment trajectory={trajectory}, "
        f"avoidance score={avoidance}. "
        f"Recommended action: {recommended_action}. "
        f"Write the 2-sentence rationale for a collections agent, naming the segment."
    )

    try:
        text = complete(
            model=MODELS['rationale'],
            system=RATIONALE_SYSTEM_PROMPT,
            user=user_content,
            max_tokens=TOKEN_BUDGETS['rationale_max_tokens'],
        )
        return text.strip()
    except Exception:
        return template_rationale(account, prediction, intel, recommended_action, segment)
