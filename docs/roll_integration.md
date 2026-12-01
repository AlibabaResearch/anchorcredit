# ROLL integration

The adapter is based on public [ROLL v0.4.0](https://github.com/alibaba/ROLL/releases/tag/v0.4.0) at commit `581046abce143e643221f8e292895c46a3b20112`. The setup script checks the full upstream commit and applies the patch to a new checkout. The optional upstream reward-system exporter requires explicit endpoint and authorization settings when enabled. Unrelated upstream benchmark data is distributed with upstream ROLL.

The supported execution path uses the VLM RLVR pipeline and a Hugging Face Qwen2.5-VL language attention forward on the FSDP2 actor. Use the ROLL Torch 2.10 environment with Transformers 5.2.0 and a compatible vLLM and FlashAttention build. Keep the backend dependency versions fixed for comparisons.

1. The reward worker emits the response-level reward and each configured component reward column.
2. The driver computes the GRPO fallback and calibrates component advantages on the complete update batch.
3. Before optimization, the current actor performs a no-grad forward to capture attention from final-answer value tokens. The actor returns routed token credit to the driver.
4. The driver restores the update batch, applies masked whitening and clipping, and hands the token-level advantages to the standard ROLL policy loss.

The baseline recipe uses the same data, model, sampling and optimization settings. Use token-level importance ratios for both methods. The initial example uses a single domain and a single-node, unpacked actor layout. See [validation](validation.md) for the configurations and operations covered by runtime checks.
