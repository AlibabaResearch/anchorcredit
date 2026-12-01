import json
from pathlib import Path

import pytest

from anchorcredit.evaluation.product8k import evaluate
from anchorcredit.evaluation.nutrition5k import evaluate_model


def test_product_original_metric_parity():
    fixture = json.loads((Path(__file__).parent / 'fixtures/product8k_reference.json').read_text())
    assert evaluate(fixture['rows']) == fixture['expected']


def test_product_joint_failure_and_dimension_permutation():
    truth = {'item_weight_cn': 10, 'item_length_cn': 2, 'item_width_cn': 3,
             'item_height_cn': 4, 'final_fold_flag': 1}
    pred = dict(truth, item_length_cn=4, item_height_cn=2)
    rows = [{'output': json.dumps(truth), 'inference_result': json.dumps(pred)},
            {'output': json.dumps(truth), 'inference_result': '{}'}]
    scores = evaluate(rows)
    assert scores['weight_rmae_pct'] == 50.
    assert scores['dimensions_rmae_pct'] == 50.
    assert scores['fold_f1_pct'] == pytest.approx(200 / 3)
    assert scores['valid_rows'] == 1


def test_nutrition_fixed_failure_denominator(tmp_path):
    truth = dict(fat_g=2., carb_g=4., protein_g=3.)
    manifest = [{'index': 0, 'dish_id': 'synthetic-0', 'ground_truth': truth},
                {'index': 1, 'dish_id': 'synthetic-1', 'ground_truth': truth}]
    predictions = tmp_path / 'predictions.jsonl'
    predictions.write_text(json.dumps({'dish_id': 'synthetic-0', 'prediction': truth}) + '\n')
    score, details = evaluate_model('synthetic', str(predictions), manifest)
    assert score['failure_aware']['macro_relative_mae_pct'] == 50.
    assert len(details) == 2
