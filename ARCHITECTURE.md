# Architecture and build order

The model is a decoder-only Transformer. Text is converted to token IDs, embedded, processed by repeated pre-normalized Transformer blocks, normalized once more, and projected back to vocabulary logits. Input embeddings and the output projection share weights.

```text
text -> BPE tokens -> token embeddings
                    -> [RMSNorm -> causal GQA + RoPE -> residual
                        RMSNorm -> SwiGLU MLP       -> residual] x N
                    -> RMSNorm -> tied vocabulary projection -> next-token probabilities
```

- **RoPE** rotates query/key vector pairs so attention knows relative token positions.
- **RMSNorm** stabilizes activations without subtracting their mean.
- **Grouped-query attention (GQA)** gives every query head its own view while sharing fewer key/value heads, reducing KV-cache memory.
- **SwiGLU** is a gated feed-forward network: `SiLU(gate(x)) * up(x)` followed by a down projection.
- **KV cache** stores prior keys and values during generation so each new token does not recompute the whole prefix.
- **No biases** are used in linear layers or normalization.

## Data and training flow

```text
streamed open datasets
  -> normalize / language + quality filters / exact + MinHash dedup
  -> train BPE tokenizer
  -> uint32 token shards + manifest
  -> pretrain next-token prediction
  -> supervised chat fine-tuning (assistant-only loss, optional LoRA)
  -> DPO preference optimization
  -> evaluation
  -> quantized or full-precision streaming server + browser UI
```

## Repository tree

```text
configs/                 model and run configurations
tokenizer/               BPE training and tokenizer wrapper
data/                    download, cleaning, dedup, token shards, loader
model/                   Llama-style Transformer and quantization
train/                   pretraining, distributed utilities, checkpoints
sft/                     chat formatting, instruction preparation, SFT/LoRA
align/                   DPO, reward model, rejection sampling
eval/                    perplexity, benchmark adapter, answer comparison
serve/                   generation, OpenAI-compatible API, web UI
tools_agent/             tool-call data and executable agent loop
tests/                   focused unit and smoke tests
```

Each stage writes ordinary files that the next stage consumes. The 25M configuration is the integration target; larger configurations change architecture numbers only.
