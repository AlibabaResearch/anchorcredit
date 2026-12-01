# ProductAttr training examples

These single-node examples use the public ROLL VLM pipeline with an FSDP2 actor,
vLLM rollout, and a CPU rule-based reward worker. They share one recipe between
AnchorCredit and ROLL GRPO. Within each dataset variant, the method flag and run
identity are the only configuration differences. The public recipe uses a
small public model and supports smoke validation without downloading ProductAttr.
Its results are separate from those of the paper's training runs.

## Model and data

Follow the [repository setup instructions](../../README.md) to install the
patched ROLL checkout and its CUDA dependencies. Run one driver process on a
Linux node, with four visible bfloat16-capable NVIDIA GPUs for the examples below.
The model and data are downloaded separately. A local model directory pins the
same weights and tokenizer for both methods.

```bash
hf download Qwen/Qwen2.5-VL-3B-Instruct \
  --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 \
  --local-dir models/qwen2.5-vl-3b
```

The [model license](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE)
applies to the separately downloaded weights.

Prepare the train and evaluation Parquet files for each released variant. The
example expects local copies under `data/released/`; adjust the input locations
to match your download. The converter can also fetch individual files from a
pinned Hugging Face dataset revision.

```bash
for variant in main five-task; do
  for split in train evaluation; do
    python -m anchorcredit.productattr.prepare \
      --variant "$variant" --split "$split" \
      --input "data/released/productattr-${variant}-${split}.parquet" \
      --output "data/roll/${variant}-${split}.parquet"
  done
done
```

## Run the matched examples

```bash
for variant in main five-task; do
  for method in grpo anchorcredit; do
    python examples/productattr/train.py \
      --variant "$variant" --method "$method" --gpus 4 \
      --model models/qwen2.5-vl-3b \
      --train-file "data/roll/${variant}-train.parquet" \
      --evaluation-file "data/roll/${variant}-evaluation.parquet" \
      --output-dir "runs/productattr-${variant}-${method}"
  done
done
```

Append `--check-config` to print the resolved YAML without starting Ray or
initializing CUDA. On a training run, the launcher also saves the resolved YAML
in the output directory. Keep model, seed, step count, and data paths identical
when comparing methods on a variant.

Validation predictions for each method are written under
`validation-predictions/step-NNNNNN.jsonl` in its output directory. Run the
offline evaluator on the matching variant. For example:

```bash
python -m anchorcredit.evaluation.product8k \
  --predictions runs/productattr-main-anchorcredit/validation-predictions/step-000010.jsonl \
  --output runs/productattr-main-anchorcredit/step-000010-scores.json
python -m anchorcredit.evaluation.five_task \
  --input runs/productattr-five-task-anchorcredit/validation-predictions/step-000010.jsonl \
  --output runs/productattr-five-task-anchorcredit/step-000010-scores.json
```

Step 0 evaluates the initial model. Later validation occurs before the update
numbered by the prediction file.

## Synthetic GPU smoke test

The smoke preset generates deterministic PNGs, text, and labels in its output
folder, then uses the same data converter, reward worker, and training pipeline
as the corresponding public-data example. It performs four prompt groups with
two responses per group on four GPUs. The validation split is separate and
evaluation runs at every step.

```bash
python examples/productattr/train.py \
  --variant main --method anchorcredit --smoke --gpus 4 --steps 2 \
  --model models/qwen2.5-vl-3b --output-dir runs/productattr-smoke
```

ROLL numbers updates from zero and first saves at step 1. The two-update smoke
run therefore writes `checkpoint-1` under a timestamped directory in
`runs/productattr-smoke/checkpoints/`. After the first run exits, pass that
directory to `--resume` and request a total of three steps for one further
update. Keep the same variant, method, model, and output directory.

```bash
find runs/productattr-smoke/checkpoints -type d -name checkpoint-1
python examples/productattr/train.py \
  --variant main --method anchorcredit --smoke --gpus 4 --steps 3 \
  --model models/qwen2.5-vl-3b --output-dir runs/productattr-smoke \
  --resume runs/productattr-smoke/checkpoints/RUN_TIMESTAMP/checkpoint-1
```

Use `--variant five-task` for the five-objective smoke test or `--method grpo`
for the baseline. Use separate output directories for those runs.
