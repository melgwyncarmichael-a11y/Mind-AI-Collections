"""
Extraction accuracy validation against ground truth labels.

Reads ground truth from the `source` JSON column on synthetic transcripts
(written by generate_transcripts.py) and compares against commitment_type
extracted by Claude in transcript_intel.

Target: >85% commitment_type accuracy.

Usage:
    cd ~/mind_ai_collections
    python -m layers.layer2_intel.validation

    # Detailed misclassification report:
    python -m layers.layer2_intel.validation --detail
"""

import json
from collections import defaultdict

from config.db_config import get_connection


def load_ground_truth(db) -> dict[str, dict]:
    """
    Returns {transcript_id: {tier, commitment_type}} for all synthetic transcripts
    (those with source JSON containing 'source': 'synthetic').
    """
    rows = db.execute(
        "SELECT transcript_id, source FROM transcripts WHERE source LIKE '%synthetic%'"
    ).fetchall()

    ground_truth = {}
    for row in rows:
        try:
            meta = json.loads(row['source'])
            if meta.get('source') == 'synthetic':
                ground_truth[row['transcript_id']] = {
                    'tier': meta['tier'],
                    'commitment_type': meta['commitment_type'],
                }
        except (json.JSONDecodeError, KeyError):
            pass
    return ground_truth


def load_extractions(db, transcript_ids: list[str]) -> dict[str, dict]:
    """
    Returns {transcript_id: {commitment_type, extraction_failed}} for
    the most recent successful extraction per transcript.
    """
    placeholders = ','.join('?' * len(transcript_ids))
    rows = db.execute(f"""
        SELECT transcript_id, commitment_type, extraction_failed
        FROM transcript_intel
        WHERE transcript_id IN ({placeholders})
        ORDER BY extracted_at DESC
    """, transcript_ids).fetchall()

    seen = set()
    extractions = {}
    for row in rows:
        tid = row['transcript_id']
        if tid not in seen:
            seen.add(tid)
            extractions[tid] = {
                'commitment_type': row['commitment_type'],
                'extraction_failed': row['extraction_failed'],
            }
    return extractions


def compute_metrics(
    ground_truth: dict[str, dict],
    extractions: dict[str, dict],
) -> dict:
    total = len(ground_truth)
    no_extraction = 0
    failed_extraction = 0
    correct = 0
    incorrect = 0

    per_class_correct: dict[str, int] = defaultdict(int)
    per_class_total: dict[str, int] = defaultdict(int)
    misclassifications: list[dict] = []

    for transcript_id, truth in ground_truth.items():
        true_ct = truth['commitment_type']
        per_class_total[true_ct] += 1

        if transcript_id not in extractions:
            no_extraction += 1
            continue

        ext = extractions[transcript_id]
        if ext['extraction_failed']:
            failed_extraction += 1
            continue

        predicted_ct = ext['commitment_type']
        if predicted_ct == true_ct:
            correct += 1
            per_class_correct[true_ct] += 1
        else:
            incorrect += 1
            misclassifications.append({
                'transcript_id': transcript_id,
                'tier': truth['tier'],
                'true': true_ct,
                'predicted': predicted_ct,
            })

    evaluated = correct + incorrect
    accuracy = correct / evaluated if evaluated > 0 else 0.0

    per_class_accuracy = {}
    for ct, total_ct in per_class_total.items():
        per_class_accuracy[ct] = {
            'correct': per_class_correct[ct],
            'total': total_ct,
            'accuracy': round(per_class_correct[ct] / total_ct, 3) if total_ct > 0 else 0.0,
        }

    return {
        'total_transcripts': total,
        'evaluated': evaluated,
        'no_extraction': no_extraction,
        'failed_extraction': failed_extraction,
        'correct': correct,
        'incorrect': incorrect,
        'accuracy': round(accuracy, 3),
        'target_met': accuracy >= 0.85,
        'per_class': per_class_accuracy,
        'misclassifications': misclassifications,
    }


def print_report(metrics: dict, detail: bool = False) -> None:
    print("\n" + "=" * 60)
    print("EXTRACTION VALIDATION REPORT")
    print("=" * 60)
    print(f"Total synthetic transcripts:  {metrics['total_transcripts']}")
    print(f"Evaluated (extraction found): {metrics['evaluated']}")
    print(f"No extraction yet:            {metrics['no_extraction']}")
    print(f"Extraction failed:            {metrics['failed_extraction']}")
    print(f"Correct:                      {metrics['correct']}")
    print(f"Incorrect:                    {metrics['incorrect']}")
    print()
    target_marker = "✓ TARGET MET" if metrics['target_met'] else "✗ BELOW TARGET"
    print(f"Overall accuracy:  {metrics['accuracy']:.1%}  (target: 85%)  {target_marker}")
    print()
    print("Per-class accuracy:")
    for ct, stats in sorted(metrics['per_class'].items()):
        bar = '█' * int(stats['accuracy'] * 20)
        print(f"  {ct:<15} {stats['accuracy']:>6.1%}  {bar}  ({stats['correct']}/{stats['total']})")

    if detail and metrics['misclassifications']:
        print()
        print("Misclassifications:")
        for m in metrics['misclassifications']:
            print(f"  {m['transcript_id']}  [{m['tier']}]  true={m['true']}  predicted={m['predicted']}")

    print("=" * 60)


def run_validation(detail: bool = False) -> dict:
    db = get_connection()

    ground_truth = load_ground_truth(db)
    if not ground_truth:
        print("No synthetic transcripts found. Run generate_transcripts.py first.")
        db.close()
        return {}

    transcript_ids = list(ground_truth.keys())
    extractions = load_extractions(db, transcript_ids)
    db.close()

    metrics = compute_metrics(ground_truth, extractions)
    print_report(metrics, detail=detail)
    return metrics


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Validate transcript extraction accuracy.")
    parser.add_argument('--detail', action='store_true',
                        help="Print misclassification detail.")
    args = parser.parse_args()

    run_validation(detail=args.detail)
