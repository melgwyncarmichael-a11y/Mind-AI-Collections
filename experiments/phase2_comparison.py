"""
Phase 1 vs Phase 2 — the hypothesis test.

Does adding transcript behavioural signals to the propensity model improve the
catch rate, and do those signals actually climb the feature-importance ranking?

To make the comparison fair, BOTH models are trained on the SAME outcomes and the
SAME train/test split — the only difference is the feature set:

    Phase 1: structural features only
    Phase 2: structural + transcript (commitment, avoidance, sentiment, promise history)

Step 0 (--rewire) regenerates the training label so it DEPENDS on behaviour. Without
this, the synthetic outcome is pure tier/DPD and the transcript features have nothing
to correlate with (that was the artifact: days_past_due ate 71% of importance).

Usage:
    python -m experiments.phase2_comparison --rewire     # rewire outcomes, then compare
    python -m experiments.phase2_comparison              # compare on existing outcomes
"""

import argparse
import random

import numpy as np
from scipy import stats
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.metrics import recall_score, precision_score

from config.db_config import get_connection
from config.model_config import DECISION_TREE_CONFIG, PHASE1_FEATURES, PHASE2_FEATURES
from layers.layer1_scoring.feature_engineering import build_feature_vector
from synthetic_generation.generate_accounts import OUTCOME_WEIGHTS

BAD_OUTCOMES = ('NO_PAYMENT', 'PROMISE_BROKEN')

# How behaviour shifts the payment outcome (percentage points on FULL vs NO payment).
COMMITMENT_ADJ = {
    'HARD_PROMISE': +0.20, 'SOFT_INTENT': +0.10, 'DEFLECTION': -0.10,
    'DISPUTE': -0.10, 'HARDSHIP': -0.05, 'AVOIDANCE': -0.25,
}


def _draw_outcome(tier, commitment, reliability, has_history) -> str:
    """Outcome probability = tier base, shifted by commitment + promise reliability."""
    w = dict(OUTCOME_WEIGHTS.get(tier, OUTCOME_WEIGHTS['MEDIUM']))
    shift = COMMITMENT_ADJ.get((commitment or '').upper(), 0.0)

    # Promise reliability is a strong behavioural signal when history exists.
    if has_history and reliability is not None:
        shift += (reliability - 0.5) * 0.40        # reliable → +, unreliable → −

    w['FULL_PAYMENT'] = max(0.0, w['FULL_PAYMENT'] + shift)
    w['NO_PAYMENT'] = max(0.0, w['NO_PAYMENT'] - shift)
    total = sum(w.values())
    w = {k: v / total for k, v in w.items()}

    r = random.random()
    c = 0.0
    for outcome, p in w.items():
        c += p
        if r <= c:
            return outcome
    return 'NO_PAYMENT'


def rewire_outcomes(db) -> int:
    """Regenerate recommendations.outcome so the label depends on behaviour."""
    rows = db.execute("""
        SELECT r.recommendation_id, a.segment AS tier,
               ti.commitment_type, ti.promise_reliability_index, ti.has_promise_history
        FROM recommendations r
        JOIN accounts a ON r.account_id = a.account_id
        LEFT JOIN transcript_intel ti ON ti.account_id = r.account_id
            AND ti.extraction_failed = 0
            AND ti.extracted_at = (
                SELECT MAX(t2.extracted_at) FROM transcript_intel t2
                WHERE t2.account_id = r.account_id AND t2.extraction_failed = 0)
        WHERE r.actioned = 1
    """).fetchall()

    updated = 0
    for row in rows:
        outcome = _draw_outcome(
            row['tier'], row['commitment_type'],
            row['promise_reliability_index'], row['has_promise_history'])
        db.execute("UPDATE recommendations SET outcome = ? WHERE recommendation_id = ?",
                   (outcome, row['recommendation_id']))
        updated += 1
    db.commit()
    return updated


def _load_dataset(db, phase: int, subset: bool = False):
    subset_clause = ""
    if subset:
        # Transcript-bearing = has a real (non-history) successfully-extracted call.
        subset_clause = """
          AND a.account_id IN (
              SELECT DISTINCT account_id FROM transcript_intel
              WHERE extraction_failed = 0 AND model_version != 'SYNTHETIC_HISTORY')
        """
    rows = db.execute(f"""
        SELECT a.*, r.outcome
        FROM accounts a
        JOIN recommendations r ON a.account_id = r.account_id
        WHERE r.outcome IS NOT NULL AND r.actioned = 1
        {subset_clause}
    """).fetchall()
    X = np.array([build_feature_vector(dict(r), db, phase=phase) for r in rows])
    y = np.array([1 if r['outcome'] in BAD_OUTCOMES else 0 for r in rows])
    return X, y


def _cv_eval(X, y, n_splits=5, n_repeats=10):
    """Repeated stratified k-fold → stable mean±std for recall and false-alarm."""
    n_pos = int(y.sum())
    n_splits = min(n_splits, n_pos) if n_pos >= 2 else 2
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    recalls, false_alarms = [], []
    for tr, te in cv.split(X, y):
        model = DecisionTreeClassifier(**DECISION_TREE_CONFIG)
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        recalls.append(recall_score(y[te], pred, zero_division=0))
        false_alarms.append(1 - precision_score(y[te], pred, zero_division=0))
    return (np.mean(recalls), np.std(recalls),
            np.mean(false_alarms), np.std(false_alarms))


def _paired_cv_eval(X1, X2, y, n_splits=5, n_repeats=10):
    """
    Paired comparison: Phase 1 and Phase 2 trained/tested on the SAME folds, so
    fold difficulty cancels. Returns per-fold recall difference (P2 − P1), a paired
    t-test, and a win/tie/loss tally across folds.
    """
    n_pos = int(y.sum())
    n_splits = min(n_splits, n_pos) if n_pos >= 2 else 2
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    r1, r2 = [], []
    for tr, te in cv.split(X1, y):           # one split stream, used for BOTH models
        m1 = DecisionTreeClassifier(**DECISION_TREE_CONFIG).fit(X1[tr], y[tr])
        m2 = DecisionTreeClassifier(**DECISION_TREE_CONFIG).fit(X2[tr], y[tr])
        r1.append(recall_score(y[te], m1.predict(X1[te]), zero_division=0))
        r2.append(recall_score(y[te], m2.predict(X2[te]), zero_division=0))
    r1, r2 = np.array(r1), np.array(r2)
    diff = r2 - r1
    tstat, pval = stats.ttest_rel(r2, r1)
    return {
        'mean_diff': diff.mean(), 'std_diff': diff.std(),
        'pval': pval, 'n_folds': len(diff),
        'wins': int((diff > 1e-9).sum()),
        'ties': int((np.abs(diff) <= 1e-9).sum()),
        'losses': int((diff < -1e-9).sum()),
    }


def _fit_full(X, y):
    model = DecisionTreeClassifier(**DECISION_TREE_CONFIG)
    model.fit(X, y)
    return model


def _print_importance(title, feats, model):
    imp = sorted(zip(feats, model.feature_importances_), key=lambda x: x[1], reverse=True)
    print(f"\n{title}")
    for i, (f, v) in enumerate(imp, 1):
        if v < 0.001 and i > 6:
            continue
        bar = '█' * int(v * 40)
        flag = '  ← transcript' if f in set(PHASE2_FEATURES) - set(PHASE1_FEATURES) else ''
        print(f"  {i:>2}. {f:34} {v:6.1%}  {bar}{flag}")


def run(rewire: bool, subset: bool = False):
    db = get_connection()

    if rewire:
        n = rewire_outcomes(db)
        print(f"Rewired {n} outcomes to depend on commitment + promise reliability.\n")

    X1, y1 = _load_dataset(db, phase=1, subset=subset)
    X2, y2 = _load_dataset(db, phase=2, subset=subset)
    db.close()

    pos = int(y1.sum())
    scope = "TRANSCRIPT-BEARING accounts only" if subset else "ALL accounts"
    print(f"Scope: {scope}")
    print(f"Dataset: {len(y1)} accounts, {pos} bad outcomes ({pos/len(y1):.0%} positive class)")
    print("Eval: repeated stratified 5-fold CV (×10) — mean ± std\n")

    cr1, sd1, fa1, _ = _cv_eval(X1, y1)
    cr2, sd2, fa2, _ = _cv_eval(X2, y2)
    m1, m2 = _fit_full(X1, y1), _fit_full(X2, y2)

    print("=" * 60)
    print("RESULT — Phase 1 (structural)  vs  Phase 2 (+ transcript)")
    print("=" * 60)
    print(f"  Catch rate (recall):   {cr1:.1%} ± {sd1:.0%}   →   {cr2:.1%} ± {sd2:.0%}   ({(cr2-cr1)*100:+.1f} pp)")
    print(f"  False alarm rate:      {fa1:.1%}        →   {fa2:.1%}        ({(fa2-fa1)*100:+.1f} pp)")

    _print_importance("PHASE 1 — feature importance:", PHASE1_FEATURES, m1)
    _print_importance("PHASE 2 — feature importance:", PHASE2_FEATURES, m2)

    transcript_feats = set(PHASE2_FEATURES) - set(PHASE1_FEATURES)
    p2_imp = dict(zip(PHASE2_FEATURES, m2.feature_importances_))
    transcript_share = sum(p2_imp[f] for f in transcript_feats)
    print(f"\nTranscript features hold {transcript_share:.0%} of Phase 2 importance.")

    # Paired per-fold test — the correct way to judge the lift (fold difficulty cancels).
    pt = _paired_cv_eval(X1, X2, y1)
    print("\n" + "-" * 60)
    print("PAIRED per-fold test (Phase 2 − Phase 1 on identical folds):")
    print(f"  mean per-fold lift:  {pt['mean_diff']*100:+.1f} pp  (std {pt['std_diff']*100:.1f} pp)")
    print(f"  folds won/tied/lost: {pt['wins']} / {pt['ties']} / {pt['losses']}  of {pt['n_folds']}")
    print(f"  paired t-test p-value: {pt['pval']:.4f}")
    significant = pt['pval'] < 0.05 and pt['mean_diff'] > 0
    verdict = "SUPPORTED" if significant else "NOT supported"
    print(f"\n  Hypothesis {verdict}"
          + (" (p < 0.05, Phase 2 > Phase 1)" if significant
             else " (lift not statistically distinguishable from zero)"))
    print("  Note: repeated-CV folds aren't fully independent, so p is approximate.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Phase 1 vs Phase 2 comparison.")
    parser.add_argument('--rewire', action='store_true',
                        help="Regenerate outcomes to depend on behaviour before comparing.")
    parser.add_argument('--subset', action='store_true',
                        help="Restrict to transcript-bearing accounts (the fair comparison).")
    args = parser.parse_args()
    run(rewire=args.rewire, subset=args.subset)
