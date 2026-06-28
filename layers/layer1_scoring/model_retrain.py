"""
Weekly retraining trigger for the propensity scoring model.

Checks whether enough new actioned outcomes have accumulated since the last
training run. If the threshold is met, trains a new model version and applies
the rollback check.

Usage:
    cd ~/mind_ai_collections
    python -m layers.layer1_scoring.model_retrain

Or call trigger_retrain_if_ready() from a scheduled job / cron.
"""

from config.db_config import get_connection
from config.model_config import RETRAINING_CONFIG
from layers.layer1_scoring.model_train import train_model

MIN_NEW_OUTCOMES = RETRAINING_CONFIG['minimum_new_records']


def _count_new_outcomes_since_last_training(db) -> tuple[int, str | None]:
    """
    Returns (new_outcome_count, last_trained_at).
    Counts actioned recommendations with a recorded outcome that post-date
    the most recent model training run.
    """
    last = db.execute(
        "SELECT trained_at FROM model_versions ORDER BY trained_at DESC LIMIT 1"
    ).fetchone()

    last_trained_at = last['trained_at'] if last else None

    if last_trained_at is None:
        count = db.execute(
            "SELECT COUNT(*) AS n FROM recommendations WHERE actioned = 1 AND outcome IS NOT NULL"
        ).fetchone()['n']
    else:
        count = db.execute("""
            SELECT COUNT(*) AS n
            FROM recommendations
            WHERE actioned = 1
              AND outcome IS NOT NULL
              AND recommended_at > ?
        """, (last_trained_at,)).fetchone()['n']

    return count, last_trained_at


def trigger_retrain_if_ready(force: bool = False) -> bool:
    """
    Trains a new model if MIN_NEW_OUTCOMES have accumulated since last training.

    force=True skips the count check — use for manual runs or testing.

    Returns True if retraining was triggered, False if skipped.
    """
    db = get_connection()

    new_outcomes, last_trained_at = _count_new_outcomes_since_last_training(db)

    if not force and new_outcomes < MIN_NEW_OUTCOMES:
        print(
            f"Retrain skipped: {new_outcomes} new outcomes since {last_trained_at or 'bootstrap'}. "
            f"Threshold: {MIN_NEW_OUTCOMES}."
        )
        db.close()
        return False

    print(
        f"Retraining triggered: {new_outcomes} new outcomes since "
        f"{last_trained_at or 'bootstrap'} (threshold: {MIN_NEW_OUTCOMES})."
    )

    version_id = train_model(db)
    db.close()
    print(f"New model version: {version_id}")
    return True


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Trigger model retraining if ready.")
    parser.add_argument('--force', action='store_true',
                        help="Retrain regardless of new outcome count.")
    args = parser.parse_args()

    triggered = trigger_retrain_if_ready(force=args.force)
    if not triggered:
        print("No retraining performed.")
