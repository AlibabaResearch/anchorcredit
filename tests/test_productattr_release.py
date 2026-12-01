import json
import math
from io import BytesIO

import pytest

from anchorcredit.evaluation.five_task import _load_input, evaluate
from anchorcredit.productattr.prepare import INPUT_HEADINGS, convert_parquet
from anchorcredit.productattr.rewards import score_response


def _answer(variant):
    result = {
        "item_weight_cn": 100,
        "item_length_cn": 300,
        "item_width_cn": 200,
        "item_height_cn": 100,
        "final_fold_flag": 1,
    }
    if variant == "five-task":
        result.update(seasonality=["Spring", "Summer"], festival=["New Year"])
    return result


def test_main_weight_bucket_and_named_dimensions():
    truth = _answer("main")
    answer = dict(truth, item_weight_cn=75, item_length_cn=100, item_height_cn=300)
    scores = score_response(json.dumps(answer), truth, variant="main")
    bucket_score = 1.0 - 0.15 * abs(math.log(75 / 100)) / math.log(4.0)
    assert scores["reward_weight"] == pytest.approx(bucket_score)
    assert scores["reward_dimensions"] == pytest.approx(1 / 3)
    assert scores["reward_fold"] == 1
    assert scores["response_level_rewards"] == pytest.approx(0.40 * bucket_score + 0.40 / 3 + 0.20)
    high_weight = dict(truth, item_weight_cn=500)
    assert score_response(json.dumps(answer), high_weight, variant="main")["reward_weight"] == pytest.approx(0.15)


def test_five_task_training_keeps_missing_tasks_at_fixed_weight():
    truth = _answer("five-task")
    answer = dict(truth, seasonality=["Spring"], festival=["New Year"])
    del answer["item_height_cn"]
    scores = score_response("Analysis. " + json.dumps(answer), truth, variant="five-task")
    assert scores["reward_dimensions"] == 0
    assert scores["reward_seasonality"] == pytest.approx(2 / 3)
    assert scores["reward_festival"] == 1
    assert scores["response_level_rewards"] == pytest.approx(0.32 + 0.16 + 0.10 * 2 / 3 + 0.10)
    assert score_response(json.dumps([answer]), truth, variant="five-task")["response_level_rewards"] == 0
    main_truth = _answer("main")
    assert score_response(json.dumps([main_truth]), main_truth, variant="main")["response_level_rewards"] == 1


def test_five_task_evaluation_validates_tasks_independently():
    truth = _answer("five-task")
    answer = dict(truth, seasonality=[" Spring ", "Autumn"], festival=["New Year"])
    answer["item_length_cn"], answer["item_width_cn"] = answer["item_width_cn"], answer["item_length_cn"]
    del answer["item_weight_cn"]
    report = evaluate([
        {"ground_truth": truth, "raw_response": "Reasoning. " + json.dumps(answer)},
        {"ground_truth": truth, "raw_response": json.dumps([truth]), "prediction": truth},
    ])
    assert report["rows"] == 2
    assert report["exact_schema_valid_rows"] == 0
    assert report["physical"]["weight_relative_mae"] == 1
    assert report["physical"]["dimension_relative_mae"] == 0.5
    assert report["physical"]["fold_f1"] == pytest.approx(2 / 3)
    assert report["seasonality"]["mean_sample_dice"] == 0.25
    assert report["festival"]["exact_set_accuracy"] == 0.5
    assert report["festival"]["balanced_accuracy_8_class"] == 0.5 / 8
    with pytest.raises(ValueError, match="invalid FiveTask ground truth"):
        evaluate([{"ground_truth": dict(truth, festival="New Year")}])


def test_five_task_loads_roll_column_dumps(tmp_path):
    truth = json.dumps(_answer("five-task"))
    path = tmp_path / "dump.jsonl"
    records = [
        {"ground_truth": [truth, truth], "responses": [truth, "unparseable"]},
        {"ground_truth": [truth], "responses": [truth]},
    ]
    path.write_text("\n".join(map(json.dumps, records)) + "\n", encoding="utf-8")
    report = evaluate(_load_input(path))
    assert report["rows"] == 3
    assert report["exact_schema_valid_rows"] == 2
    path.write_text(json.dumps({"ground_truth": [truth], "responses": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="unaligned"):
        _load_input(path)


def _source_row(variant):
    image_module = pytest.importorskip("PIL.Image")
    image = BytesIO()
    image_module.new("RGB", (32, 32), color="red").save(image, format="PNG")
    result = {
        **dict.fromkeys(INPUT_HEADINGS, "synthetic"),
        **_answer(variant),
        "sample_id": "synthetic-1",
        "split": "train",
        "image": {"bytes": image.getvalue(), "path": None},
        "unrelated_input_column": "ignore this value",
    }
    if variant == "five-task":
        result["festival"] = result["festival"][0]
    return result


@pytest.mark.parametrize("variant", ["main", "five-task"])
def test_convert_parquet(variant, tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    source = tmp_path / "source.parquet"
    output = tmp_path / "roll.parquet"
    row = _source_row(variant)
    pq.write_table(pa.Table.from_pylist([row]), source)
    assert convert_parquet(source, output, variant=variant, split="train", expected_rows=1) == 1
    table = pq.read_table(output)
    converted = table.to_pylist()[0]
    assert "unrelated_input_column" not in converted
    assert converted["data_source"] == converted["ability"] == "productattr"
    assert converted["images"] == [row["image"]]
    assert converted["prompt"][0]["content"][0]["type"] == "image"
    assert json.loads(converted["reward_model"]["ground_truth"]) == _answer(variant)
    features = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
    assert features["images"] == [{"_type": "Image"}]


def test_convert_rejects_bad_rows_without_partial_output(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    source = tmp_path / "source.parquet"
    output = tmp_path / "roll.parquet"
    row = _source_row("main")
    pq.write_table(pa.Table.from_pylist([row, row]), source)
    with pytest.raises(ValueError, match="duplicate sample_id"):
        convert_parquet(source, output, variant="main", split="train")
    assert not output.exists()
    assert sorted(tmp_path.iterdir()) == [source]
