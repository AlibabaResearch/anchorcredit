"""Train the matched ProductAttr examples with the patched public ROLL VLM pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import yaml


CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")
WORKER_MODULE = "anchorcredit.productattr.roll_worker"
REWARD_WORKERS = {
    "main": f"{WORKER_MODULE}.ProductAttrRewardWorker",
    "five-task": f"{WORKER_MODULE}.ProductAttrFiveTaskRewardWorker",
}
MAIN_COMPONENTS = [
    {"label": "weight", "reward_keys": ["reward_weight"], "json_fields": ["item_weight_cn"]},
    {
        "label": "dimensions",
        "reward_keys": ["reward_dimensions"],
        "json_fields": ["item_length_cn", "item_width_cn", "item_height_cn"],
    },
    {"label": "fold", "reward_keys": ["reward_fold"], "json_fields": ["final_fold_flag"]},
]
EXTRA_COMPONENTS = [
    {"label": "seasonality", "reward_keys": ["reward_seasonality"], "json_fields": ["seasonality"]},
    {"label": "festival", "reward_keys": ["reward_festival"], "json_fields": ["festival"]},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("grpo", "anchorcredit"), required=True)
    parser.add_argument("--variant", choices=REWARD_WORKERS, required=True)
    parser.add_argument("--train-file", type=Path, help="Prepared ROLL training Parquet.")
    parser.add_argument("--evaluation-file", type=Path, help="Prepared ROLL evaluation Parquet.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Local run and checkpoint directory.")
    parser.add_argument("--model", help="Model ID or a local Hugging Face model snapshot.")
    parser.add_argument("--gpus", type=int, default=4, help="Number of visible GPUs on one node (default: 4).")
    parser.add_argument("--steps", type=int, help="Total updates, including prior updates on resume.")
    parser.add_argument("--resume", type=Path, help="Local checkpoint-N directory from the same recipe.")
    parser.add_argument("--smoke", action="store_true", help="Use a small synthetic image-text dataset.")
    parser.add_argument("--check-config", action="store_true", help="Print the resolved YAML without starting Ray.")
    args = parser.parse_args()
    if args.gpus < 1 or (args.steps is not None and args.steps < 1):
        parser.error("--gpus and --steps must be positive")
    if args.smoke:
        if args.train_file is not None or args.evaluation_file is not None:
            parser.error("--smoke generates its own inputs")
    else:
        if args.train_file is None or args.evaluation_file is None:
            parser.error("provide --train-file and --evaluation-file, or use --smoke")
        for path in (args.train_file, args.evaluation_file):
            if path.suffix.lower() != ".parquet" or not path.is_file():
                parser.error(f"expected an existing Parquet file: {path}")
        if args.train_file.resolve() == args.evaluation_file.resolve():
            parser.error("the training split and evaluation split must be separate files")
    return args


def build_config(args: argparse.Namespace) -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    output = args.output_dir.resolve()
    cfg["exp_name"] = f"productattr-{args.variant}-{args.method}"
    cfg["output_dir"] = str(output)
    cfg["base_dir"] = str(output)
    cfg["logging_dir"] = str(output / "logs")
    cfg["anchorcredit_validation_dump_dir"] = str(output / "validation-predictions")
    cfg["checkpoint_config"] = {
        "type": "file_system",
        "output_dir": str(output / "checkpoints"),
        "async_upload": False,
    }
    cfg["anchorcredit_enabled"] = args.method == "anchorcredit"
    cfg["anchorcredit_components"] = MAIN_COMPONENTS + (
        EXTRA_COMPONENTS if args.variant == "five-task" else []
    )
    if args.model:
        model_path = Path(args.model).expanduser()
        cfg["pretrain"] = str(model_path.resolve()) if model_path.is_dir() else args.model

    if args.smoke:
        data_dir = output / "synthetic-data"
        train_file = data_dir / f"{args.variant}-train.parquet"
        eval_file = data_dir / f"{args.variant}-evaluation.parquet"
        cfg.update(
            max_steps=2,
            save_steps=1,
            eval_steps=1,
            rollout_batch_size=max(2, args.gpus),
            num_return_sequences_in_group=2,
            prompt_length=1024,
            response_length=384,
        )
        cfg["actor_infer"]["strategy_args"]["strategy_config"]["enforce_eager"] = True
    else:
        train_file = args.train_file.resolve()
        eval_file = args.evaluation_file.resolve()
    if args.steps is not None:
        cfg["max_steps"] = args.steps

    cfg["resume_from_checkpoint"] = False
    if args.resume is not None:
        checkpoint = args.resume.resolve()
        state_path = checkpoint / "pipeline" / "worker_state_pipeline.json"
        if not state_path.is_file():
            raise ValueError(f"no ROLL pipeline checkpoint state at {state_path}")
        step = json.loads(state_path.read_text(encoding="utf-8"))["step"]
        if cfg["max_steps"] <= step + 1:
            raise ValueError(f"--steps must exceed {step + 1} to run a new update after this checkpoint")
        cfg["resume_from_checkpoint"] = str(checkpoint)

    actor_train = cfg["actor_train"]
    actor_infer = cfg["actor_infer"]
    actor_train["data_args"]["file_name"] = [str(train_file)]
    cfg["validation"]["data_args"]["file_name"] = [str(eval_file)]
    cfg["validation"]["generating_args"]["max_new_tokens"] = cfg["response_length"]
    actor_infer["generating_args"]["max_new_tokens"] = cfg["response_length"]
    actor_infer["generating_args"]["num_return_sequences"] = cfg["num_return_sequences_in_group"]

    devices = list(range(args.gpus))
    actor_train["device_mapping"] = devices
    actor_infer["device_mapping"] = devices.copy()
    actor_train["strategy_args"]["strategy_config"]["fsdp_size"] = args.gpus
    actor_infer["strategy_args"]["strategy_config"]["max_model_len"] = (
        cfg["prompt_length"] + cfg["response_length"]
    )
    responses = cfg["rollout_batch_size"] * cfg["num_return_sequences_in_group"]
    if responses % args.gpus or cfg["rollout_batch_size"] % args.gpus:
        raise ValueError("the requested GPU count must divide the shared recipe's rollout batch")
    actor_train["training_args"]["gradient_accumulation_steps"] = responses // args.gpus
    reward = cfg["rewards"]["productattr"]
    reward["worker_cls"] = REWARD_WORKERS[args.variant]
    reward["model_args"] = {"model_name_or_path": cfg["pretrain"]}
    return cfg


def check_data_files(cfg: dict) -> None:
    import pyarrow.parquet as pq

    train_file = cfg["actor_train"]["data_args"]["file_name"][0]
    eval_file = cfg["validation"]["data_args"]["file_name"][0]
    required = {"sample_id", "split", "prompt", "images", "data_source", "reward_model"}
    for path, split, minimum_rows in (
        (train_file, "train", cfg["rollout_batch_size"]),
        (eval_file, "evaluation", 1),
    ):
        data = pq.ParquetFile(path)
        if not required <= set(data.schema_arrow.names):
            raise ValueError(f"{path} is missing ROLL fields. Run anchorcredit.productattr.prepare first.")
        if data.metadata.num_rows < minimum_rows:
            raise ValueError(f"{path} needs at least {minimum_rows} rows for this recipe")
        first = next(data.iter_batches(batch_size=1, columns=["split", "data_source"])).to_pylist()[0]
        if first != {"split": split, "data_source": "productattr"}:
            raise ValueError(f"{path} is not the prepared ProductAttr {split} split")


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    config_text = yaml.safe_dump(cfg, sort_keys=False)
    if args.check_config:
        if not args.smoke:
            check_data_files(cfg)
        print(config_text, end="")
        return

    import torch
    from dacite import Config, from_dict
    from roll.distributed.scheduler.initialize import init
    from roll.pipeline.rlvr.rlvr_config import RLVRConfig

    if "anchorcredit_enabled" not in {field.name for field in fields(RLVRConfig)}:
        raise RuntimeError("install the AnchorCredit-patched public ROLL checkout first")
    if torch.cuda.device_count() != args.gpus:
        raise RuntimeError(f"expected exactly {args.gpus} visible CUDA GPUs; set CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("this recipe requires CUDA GPUs with bfloat16 support")

    if args.smoke:
        from smoke_data import build_smoke_data

        build_smoke_data(
            Path(cfg["output_dir"]) / "synthetic-data",
            args.variant,
            max(8, cfg["rollout_batch_size"]),
        )
    check_data_files(cfg)
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / f"resolved-config-{cfg['max_steps']}.yaml").write_text(config_text, encoding="utf-8")

    pipeline_config = from_dict(data_class=RLVRConfig, data=cfg, config=Config(strict=True))
    from roll.pipeline.rlvr.rlvr_vlm_pipeline import RLVRVLMPipeline

    init()
    RLVRVLMPipeline(pipeline_config=pipeline_config).run()


if __name__ == "__main__":
    main()
