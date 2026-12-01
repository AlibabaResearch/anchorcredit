# AnchorCredit

AnchorCredit assigns credit from multiple verifiable rewards to individual output tokens. It anchors each reward component at the corresponding JSON answer values and routes credit to the reasoning sentences most strongly associated with those values.

This repository provides the numerical package, a pinned public ROLL adapter, ProductAttr training recipes and offline evaluators. Obtain ProductAttr and ProductAttr-FiveTask through their separate dataset release and consult its license for data usage.

## Check the numerical core

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

The CPU tests include synthetic routing and metric references. See [validation](docs/validation.md) for the scope of each check.

## Set up ROLL

Use the pinned [ROLL v0.4.0](https://github.com/alibaba/ROLL/releases/tag/v0.4.0) Torch 2.10 environment. The adapter targets the VLM RLVR pipeline with a Qwen2.5-VL actor, FSDP2 training and vLLM rollout. See [ROLL integration](docs/roll_integration.md) for dependencies and the supported execution path.

```bash
python scripts/setup_roll.py checkout ../ROLL-AnchorCredit
python -m pip install --no-deps -e ../ROLL-AnchorCredit
python -m pip install -e '.[data,attention]'
python examples/productattr/train.py --help
```

Install the pinned ROLL runtime dependencies before the ROLL editable install. Build the source bundle with `python scripts/setup_roll.py package ROLL-AnchorCredit.tar.gz` from a clean AnchorCredit checkout. It includes both source trees and expects ProductAttr from its separate release. For the bundle, install the included `ROLL/` and `anchorcredit/` directories and run the same entry point from the latter.

## Prepare data and run the examples

The [ProductAttr data contract](docs/productattr.md) covers the required columns, release revision, split, units, task labels and mapping into a VLM prompt. See [ProductAttr training](examples/productattr/README.md) for matching AnchorCredit and GRPO recipes and a synthetic smoke example.

For physical attributes, the offline evaluator reads JSONL records with a ground-truth JSON string in `output` and generated text in `inference_result`.

```bash
python -m anchorcredit.evaluation.product8k \
  --predictions predictions.jsonl --output metrics.json
python -m anchorcredit.evaluation.five_task --help
python -m anchorcredit.evaluation.nutrition5k --help
```

The Nutrition5k evaluator scores saved predictions by dish ID on the Macro-3 task. ProductAttr and Nutrition5k use distinct parse and scoring rules.

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [code provenance](docs/extraction_provenance.json) for attribution.
