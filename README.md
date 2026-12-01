# AnchorCredit: Output-Anchored Credit Assignment for Structured Generation with Multiple Verifiable Rewards

[Paper](https://arxiv.org/abs/2611.30881) · [PDF](https://arxiv.org/pdf/2611.30881) · [Run the examples](#prepare-data-and-run-the-examples) · [Citation](#citation)

Gen Li, Pengyang Xie, Xiao Xiao, Chuanzhi Tong, Ziyang Ji, Zhigang Xu, Huiwen Bai, Zihao Xing, Yanxiang Zhou, Yifei Yuan, and Xiaoqing Wang

## Overview

In structured generation, different parts of an answer can be scored independently. A single response-level advantage may penalize the reasoning behind a correct answer field when other fields are wrong. In the example below, the model correctly predicts that a ceramic mug does not fold, while its weight and dimension predictions receive negative feedback.

![A ceramic-mug prediction illustrating how a shared GRPO advantage penalizes correct foldability reasoning, while AnchorCredit preserves its positive credit.](docs/images/credit-misassignment.png)

AnchorCredit uses the generated tokens for each answer field as anchors. Attention from those anchors to earlier reasoning sentences estimates which reward components are relevant to each sentence. The method gates those associations, handles conflicting signs, and assigns token-level advantages for the policy update.

![AnchorCredit method showing output-anchor attention, sentence-to-component association scores, candidate gating, and signed credit assignment.](docs/images/anchorcredit-method.png)

This repository includes the numerical implementation, a patch for public ROLL v0.4.0, ProductAttr training examples, and offline evaluators. The ProductAttr and ProductAttr-FiveTask datasets are planned for separate release. The synthetic smoke recipe runs without either dataset.

## Results from the paper

Selected Qwen3.5-4B results from Section 5 of the paper. Values are percentages, averaged over three decoding seeds for one fixed checkpoint per method.

| Method | ProductAttr weight RMAE ↓ | ProductAttr dimensions RMAE ↓ | ProductAttr foldability F1 ↑ | Nutrition5k average RMAE ↓ |
| :--- | ---: | ---: | ---: | ---: |
| GRPO | 30.86 | 22.48 | 89.55 | 35.02 |
| GRPO + AnchorCredit | **25.12** | **19.68** | **91.31** | **33.05** |

The examples below use Qwen2.5-VL-3B to demonstrate the public ROLL integration. See the [paper](https://arxiv.org/abs/2611.30881) for training settings, full baselines, and independent training-seed results.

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

## Citation

If you use AnchorCredit in your work, please cite the paper.

```bibtex
@misc{li2026anchorcredit,
  title         = {AnchorCredit: Output-Anchored Credit Assignment for Structured Generation with Multiple Verifiable Rewards},
  author        = {Li, Gen and Xie, Pengyang and Xiao, Xiao and Tong, Chuanzhi and Ji, Ziyang and Xu, Zhigang and Bai, Huiwen and Xing, Zihao and Zhou, Yanxiang and Yuan, Yifei and Wang, Xiaoqing},
  year          = {2026},
  eprint        = {2611.30881},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.30881}
}
```

## License

Code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [code provenance](docs/extraction_provenance.json) for attribution. The images above are Figures 1 and 2 of the [AnchorCredit paper](https://arxiv.org/abs/2611.30881v1), reproduced under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
