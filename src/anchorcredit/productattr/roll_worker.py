"""ROLL's reward-worker interface for the ProductAttr tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from roll.distributed.executor.worker import Worker
from roll.distributed.scheduler.decorator import Dispatch, register
from roll.distributed.scheduler.protocol import DataProto
from roll.models.model_providers import default_tokenizer_provider

from .rewards import RESPONSE_WEIGHTS, score_response

if TYPE_CHECKING:
    from roll.configs.worker_config import WorkerConfig
    from roll.pipeline.rlvr.rlvr_config import RLVRConfig


class ProductAttrRewardWorker(Worker):
    """Emit the physical reward columns and the shared response score."""

    variant = "main"

    def __init__(self, worker_config: WorkerConfig) -> None:
        super().__init__(worker_config=worker_config)
        self.rank_info.dp_rank = self.rank_info.rank
        self.rank_info.dp_size = self.rank_info.world_size
        self.tokenizer = None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def initialize(self, pipeline_config: RLVRConfig) -> None:
        super().initialize(pipeline_config)
        self.tokenizer = default_tokenizer_provider(model_args=pipeline_config.actor_train.model_args)

    @register(dispatch_mode=Dispatch.DP_MP_COMPUTE, clear_cache=False)
    def compute_rewards(self, data: DataProto) -> DataProto:
        if self.tokenizer is None:
            raise RuntimeError("ProductAttr reward worker has not been initialized")
        ids = data.batch["responses"]
        responses = self.tokenizer.batch_decode(ids, skip_special_tokens=False)
        ground_truths = data.non_tensor_batch["ground_truth"]
        columns = {f"reward_{task}": [] for task in RESPONSE_WEIGHTS[self.variant]}
        columns["response_level_rewards"] = []
        for response, ground_truth in zip(responses, ground_truths, strict=True):
            result = score_response(response, ground_truth, variant=self.variant)
            for key, values in columns.items():
                values.append(result[key])
        output = {
            key: torch.tensor(values, dtype=torch.float32, device=ids.device)
            for key, values in columns.items()
        }
        output["scores"] = output["response_level_rewards"].clone()
        output["token_level_rewards"] = torch.zeros_like(ids, dtype=torch.float32)
        metrics = {
            f"productattr/{key}": sum(values) / len(values)
            for key, values in columns.items() if values
        }
        return DataProto.from_dict(tensors=output, meta_info={"metrics": metrics})


class ProductAttrFiveTaskRewardWorker(ProductAttrRewardWorker):
    """Add separate seasonality and festival reward columns."""

    variant = "five-task"
