"""CPU contract checks for the opt-in ROLL patch, using an in-process worker double."""

from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from anchorcredit.advantages import component_advantages, finalize_credit


class TensorColumns(dict):
    @property
    def device(self):
        return self["input_ids"].device


class Batch:
    def __init__(self, columns, multimodal=None, meta_info=None):
        self.batch = TensorColumns(columns)
        self.non_tensor_batch = {"multi_modal_inputs": multimodal} if multimodal is not None else {}
        self.meta_info = meta_info if meta_info is not None else {}

    def __len__(self):
        return len(next(iter(self.batch.values())))

    def clone(self):
        return Batch(
            {key: value.clone() for key, value in self.batch.items()},
            self.non_tensor_batch.get("multi_modal_inputs"),
            dict(self.meta_info),
        )

    def __getitem__(self, rows):
        features = self.non_tensor_batch.get("multi_modal_inputs")
        return Batch(
            {key: value[rows] for key, value in self.batch.items()},
            features[rows] if features is not None else None,
            self.meta_info,
        )

    def to(self, device):
        return self

    @classmethod
    def from_dict(cls, tensors):
        return cls(tensors)

    @staticmethod
    def materialize_concat(data_refs):
        return data_refs


def pad_batch(batch, dp_size):
    pad_size = (-len(batch)) % dp_size
    if not pad_size:
        return batch, 0
    assert pad_size < len(batch)
    features = batch.non_tensor_batch.get("multi_modal_inputs")
    return Batch(
        {name: torch.cat((value, value[:pad_size])) for name, value in batch.batch.items()},
        features + features[:pad_size] if features is not None else None,
        batch.meta_info,
    ), pad_size


@pytest.fixture
def patched_modules(tmp_path, monkeypatch):
    git = shutil.which("git")
    if not git:
        pytest.skip("git is required to apply the public ROLL integration patch")
    patch = Path(__file__).resolve().parents[1] / "roll_patch/anchorcredit.patch"
    subprocess.run(
        [git, "apply", "--include=roll/pipeline/rlvr/anchorcredit_*.py", str(patch)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )

    def stub(name, **symbols):
        module = ModuleType(name)
        vars(module).update(symbols)
        monkeypatch.setitem(sys.modules, name, module)

    def load(module_name):
        fullname = f"roll.pipeline.rlvr.{module_name}"
        source = tmp_path / "roll/pipeline/rlvr" / f"{module_name}.py"
        spec = importlib.util.spec_from_file_location(fullname, source)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, fullname, module)
        spec.loader.exec_module(module)
        return module

    stub("roll.distributed.scheduler.protocol", DataProto=Batch, pad_dataproto_to_divisor=pad_batch)
    stub(
        "roll.distributed.scheduler.decorator",
        Dispatch=SimpleNamespace(DP_MP_COMPUTE=1),
        register=lambda **kwargs: lambda method: method,
    )
    stub("roll.pipeline.rlvr.actor_worker", ActorWorker=object)
    stub("roll.platforms", current_platform=SimpleNamespace(device_type="cpu"))
    stub("roll.utils.context_managers", state_offload_manger=contextmanager(lambda **kwargs: iter([None])))
    stub("roll.utils.offload_states", OffloadStateType=SimpleNamespace(model_params=1))
    return load("anchorcredit_integration"), load("anchorcredit_worker"), load("anchorcredit_validation")


def sample_config():
    return SimpleNamespace(
        num_return_sequences_in_group=2,
        anchorcredit_components=[
            {"label": "weight", "reward_keys": ["reward_weight"], "json_fields": ["item_weight_cn"]},
            {"label": "fold", "reward_keys": ["reward_fold"], "json_fields": ["final_fold_flag"]},
        ],
        anchorcredit_min_reasoning_tokens=10,
        anchorcredit_gap_threshold=0.5,
        advantage_clip=0.9,
    )


def test_driver_finalizes_reordered_real_rows_once(patched_modules):
    driver, _, _ = patched_modules
    config = sample_config()
    base = torch.tensor([[-1., -1., 0.], [1., 1., 1.], [0., -1., -1.], [1., 1., 0.]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [0, 1, 1], [1, 1, 0]])
    weights = torch.tensor([0., 2., 3., 1.])
    folds = torch.tensor([1., 0., 1., 0.])
    batch = Batch({
        "input_ids": torch.ones(4, 4, dtype=torch.long),
        "anchorcredit_group_id": torch.tensor([8, 8, 9, 9]),
        "advantages": base,
        "final_response_mask": mask,
        "reward_weight": weights,
        "reward_fold": folds,
    })
    attributed = []
    offset = torch.arange(6).float().unsqueeze(1)

    class Actor:
        dp_size = 3

        def anchorcredit_redistribute(self, data, *, blocking):
            assert not blocking
            assert len(data) == 6
            torch.testing.assert_close(
                data.batch["anchorcredit_component_advantages"][:4],
                component_advantages(
                    {"reward_weight": weights, "reward_fold": folds},
                    [["reward_weight"], ["reward_fold"]],
                    2,
                    mask,
                ),
            )
            routed = data.batch["anchorcredit_fallback_credit"] + offset
            attributed.append(routed[:4])
            order = torch.tensor([5, 3, 1, 4, 0, 2])
            return Batch({
                "anchorcredit_row_id": data.batch["anchorcredit_row_id"][order],
                "anchorcredit_routed_credit": routed[order],
            })

    driver.apply_anchorcredit(batch, Actor(), config)
    torch.testing.assert_close(
        batch.batch["advantages"],
        finalize_credit(attributed[0], mask, config.advantage_clip),
    )
    assert "anchorcredit_row_id" not in batch.batch
    assert "anchorcredit_component_advantages" not in batch.batch


def test_driver_rejects_crossed_groups_and_missing_reward(patched_modules):
    driver, _, _ = patched_modules
    config = sample_config()
    batch = Batch({
        "input_ids": torch.ones(2, 3, dtype=torch.long),
        "anchorcredit_group_id": torch.tensor([1, 2]),
        "final_response_mask": torch.ones(2, 2),
        "advantages": torch.ones(2, 2),
    })
    with pytest.raises(ValueError, match="contiguous"):
        driver.apply_anchorcredit(batch, None, config)
    batch.batch["anchorcredit_group_id"][:] = 1
    with pytest.raises(ValueError, match="reward_weight"):
        driver.apply_anchorcredit(batch, None, config)


def test_worker_slices_multimodal_inputs_with_attention_masks(patched_modules, monkeypatch):
    _, worker_module, _ = patched_modules
    decoder = SimpleNamespace(layers=[SimpleNamespace(self_attn=object())])
    model = SimpleNamespace(model=SimpleNamespace(language_model=decoder))
    config = sample_config()
    microbatch_sizes = []

    class Strategy:
        def unwrap_model(self):
            return model

        def forward_step(self, batch, forward_func):
            microbatch_sizes.append(len(batch))
            assert batch.meta_info["micro_batch_size"] == len(batch)
            assert not batch.meta_info["forward_args"]["use_cache"]
            ids = batch.batch["anchorcredit_row_id"].tolist()
            assert [row["image_row"] for row in batch.non_tensor_batch["multi_modal_inputs"]] == ids
            return forward_func(batch, torch.zeros(len(batch), 1))[1]

    @contextmanager
    def capture(candidate, anchors, mask, *, allowed_modules):
        assert candidate is model
        assert anchors.shape == mask.shape
        assert allowed_modules == {id(decoder.layers[0].self_attn)}
        yield SimpleNamespace(
            errors=[], finalize=lambda: SimpleNamespace(layer_count=1)
        )

    monkeypatch.setattr(worker_module, "capture_sparse_attention_rows", capture)
    monkeypatch.setattr(worker_module, "build_attribute_anchor_mask", lambda ids, *args: ids.bool())
    monkeypatch.setattr(worker_module, "route_credit", lambda *args, **kwargs: args[6] + 1)
    worker = worker_module.AnchorCreditActorWorker()
    worker.rank_info = SimpleNamespace(tp_size=1, pp_size=1, cp_size=1)
    worker.pipeline_config = config
    worker.worker_config = SimpleNamespace(infer_batch_size=2)
    worker.cluster_name = "actor_train"
    worker.strategy = Strategy()
    worker.tokenizer = None
    batch = Batch(
        {
            "input_ids": torch.ones(3, 4, dtype=torch.long),
            "attention_mask": torch.ones(3, 4),
            "origin_response_mask": torch.tensor([[0, 1, 1, 1]] * 3),
            "position_ids": torch.zeros(3, 3, 4),
            "anchorcredit_component_advantages": torch.zeros(3, 2),
            "anchorcredit_fallback_credit": torch.arange(9).reshape(3, 3).float(),
            "anchorcredit_row_id": torch.arange(3),
        },
        [{"image_row": row} for row in range(3)],
    )
    routed = worker.anchorcredit_redistribute(batch)
    assert microbatch_sizes == [2, 1]
    torch.testing.assert_close(routed.batch["anchorcredit_row_id"], torch.arange(3))
    torch.testing.assert_close(
        routed.batch["anchorcredit_routed_credit"],
        batch.batch["anchorcredit_fallback_credit"] + 1,
    )
    assert not batch.meta_info


def test_validation_dump_is_aligned_and_immutable(patched_modules, tmp_path):
    _, _, export = patched_modules

    class Tokenizer:
        def batch_decode(self, responses, *, skip_special_tokens):
            assert skip_special_tokens
            return [f'<think>Plan</think>{{"item_weight_cn":{row[0].item()}}}' for row in responses]

    batch = Batch({"responses": torch.tensor([[11, 0], [22, 0]])})
    batch.non_tensor_batch.update(
        ground_truth=['{"item_weight_cn":12}', {"item_weight_cn": 23}],
        sample_id=["synthetic-a", "synthetic-b"],
    )
    directory = tmp_path / "validation"
    target = export.write_validation_predictions(batch, Tokenizer(), directory, 3)
    assert target.name == "step-000003.jsonl"
    original = target.read_bytes()
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert [row["sample_id"] for row in rows] == ["synthetic-a", "synthetic-b"]
    assert [json.loads(row["output"])["item_weight_cn"] for row in rows] == [12, 23]
    assert [row["inference_result"].split("</think>")[1] for row in rows] == [
        '{"item_weight_cn":11}',
        '{"item_weight_cn":22}',
    ]
    inode = target.stat().st_ino
    assert export.write_validation_predictions(batch, Tokenizer(), directory, 3) == target
    assert target.stat().st_ino == inode
    batch.batch["responses"][0, 0] = 99
    with pytest.raises(FileExistsError, match="anchorcredit_validation_dump_dir"):
        export.write_validation_predictions(batch, Tokenizer(), directory, 3)
    assert target.read_bytes() == original
    assert list(directory.iterdir()) == [target]
    assert export.write_validation_predictions(batch, Tokenizer(), directory, 4).name == "step-000004.jsonl"


def test_validation_dump_rejects_bad_alignment_without_partial_file(patched_modules, tmp_path):
    _, _, export = patched_modules
    batch = Batch({"responses": torch.tensor([[1], [2]])})
    batch.non_tensor_batch["reward_model"] = [{"ground_truth": {"item_weight_cn": 1}}]
    tokenizer = SimpleNamespace(batch_decode=lambda *args, **kwargs: ["one", "two"])
    with pytest.raises(ValueError, match="row-aligned"):
        export.write_validation_predictions(batch, tokenizer, tmp_path, 0)
    assert not (tmp_path / "step-000000.jsonl").exists()
