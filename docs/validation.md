# Validation record

The release adapter targets public ROLL v0.4.0 at
`581046abce143e643221f8e292895c46a3b20112`.

## Local checks

- The patch applies cleanly to the pinned upstream tree.
- Numerical regression covers 72 synthetic routing scenarios and 120 synthetic Product8k predictions. The fixture checks preserve the frozen routing and scoring results.
- CPU integration checks cover complete-batch whitening, distributed padding and ordering, multimodal row alignment and validation prediction export.
- Both ProductAttr variants are prepared and checked against the public VLM data loader using synthetic images.
- The FiveTask evaluator covers physical metrics and the distinct seasonality and festival metric protocols.

## Four-GPU smoke test

The [synthetic smoke recipe](../examples/productattr/README.md#synthetic-gpu-smoke-test)
completed on four NVIDIA A100 GPUs with FSDP2 and vLLM, using
Qwen2.5-VL-3B-Instruct at revision `66285546d2b821cf421d4f5eb2576359d3770cd3`.

- ProductAttr Main with AnchorCredit completed two updates and saved `checkpoint-1`.
- Resuming `checkpoint-1` completed another update and saved `checkpoint-2`.
- ProductAttr Main with GRPO and ProductAttr-FiveTask with AnchorCredit each completed one update.

The test used PyTorch 2.10.0, CUDA 12.8, Transformers 5.2.0, FlashAttention
2.8.3, Ray 2.48.0 and vLLM `0.16.0rc2.dev447+g3bbb2046f.d20260227.cu128`.

The smoke recipe checks integration on synthetic inputs. Paper-result reproduction and other model and backend combinations require their own validation.
