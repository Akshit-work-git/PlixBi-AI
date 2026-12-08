# Build a Llama-style chat model from scratch

This repository is a complete teaching and research pipeline: raw public text enters at one end; an OpenAI-compatible chat server comes out the other. It does **not** hide the model behind Transformers or a hosted training API. The neural network, cache, loss, training loops, LoRA, DPO, quantization, sampling, and agent loop are implemented here in PyTorch.

Start with [ARCHITECTURE.md](ARCHITECTURE.md). The default 25M model is an integration test that can learn syntax and basic patterns; it will not rival a commercial assistant. Competitive quality comes from excellent data, many tokens, careful evaluations, and scaling—not architecture alone.

## 0. Install and verify

Use Python 3.10–3.12 and a CUDA build of PyTorch. From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
pytest
```

On Windows PowerShell, activation is `.venv\Scripts\Activate.ps1`. On a CUDA machine, install the matching PyTorch wheel from the [official PyTorch selector](https://pytorch.org/get-started/locally/) before `pip install -e ...`.

**Colab:** upload this folder to Drive, select **Runtime → Change runtime type → GPU**, then:

```bash
%cd /content/drive/MyDrive/llm-from-scratch
!pip install -q -e '.[dev]'
!pytest
```

**Cloud GPU:** use an Ubuntu CUDA/PyTorch image, copy the project to `~/llm-from-scratch`, then:

```bash
cd ~/llm-from-scratch
pip install -e '.[dev]'
pytest
nvidia-smi
```

The preset files are `configs/model_25m.yaml`, `model_125m.yaml`, `model_350m.yaml`, and `model_1b.yaml`. Copy any preset to `configs/model_custom.yaml` and edit numbers only. `dim / n_heads` must be even, and `n_heads` must divide evenly by `n_kv_heads`.

To extend a model trained at 1,024 tokens to 8,192, set `max_seq_len: 8192` and start with `rope_scaling: 8.0`, then continue training on a mixture containing long documents at a lower learning rate. Scaling divides RoPE positions by that factor; it makes longer positions representable, but continued training is what teaches the model to use them. Validate short-context quality because aggressive scaling can trade away positional resolution.

## Stage 1 — data and tokenizer

Language models learn by guessing the next token. This stage streams a bounded sample, normalizes Unicode and whitespace, rejects low-quality or non-English pages, removes exact duplicates, and uses MinHash to catch near-duplicates. It then learns byte-level BPE: frequent byte sequences become reusable tokens. Finally, token IDs are written as `uint32` memory-mapped shards, so training does not parse JSON in its hot loop.

The code sampler uses `bigcode/the-stack-smol`, which is open but gated: accept its terms on Hugging Face and run `huggingface-cli login`. Code licenses and attribution obligations still apply. For an unauthenticated smoke test, omit `code`; do not silently redistribute code without provenance.

**Colab free GPU (CPU is used for this stage):**

```bash
!python -m data.download --output artifacts/raw/clean.jsonl --sources fineweb wikipedia math --samples-per-source 500
!python -m tokenizer.train_tokenizer --input artifacts/raw/clean.jsonl --output artifacts/tokenizer.json --vocab-size 32000
!python -m data.tokenize_shards --input artifacts/raw/clean.jsonl --tokenizer artifacts/tokenizer.json --output-dir artifacts/tokens --shard-tokens 2000000
!pytest tests/test_tokenizer.py tests/test_data.py
```

**Cloud (larger but still a pilot):**

```bash
huggingface-cli login
python -m data.download --output artifacts/raw/clean.jsonl --sources fineweb wikipedia code math --samples-per-source 100000
python -m tokenizer.train_tokenizer --input artifacts/raw/clean.jsonl --output artifacts/tokenizer.json --vocab-size 32000
python -m data.tokenize_shards --input artifacts/raw/clean.jsonl --tokenizer artifacts/tokenizer.json --output-dir artifacts/tokens --shard-tokens 100000000
pytest tests/test_tokenizer.py tests/test_data.py
```

For a production corpus, persist document IDs and source/license metadata, run global dedup across all workers, scan for secrets and personal data, hold out entire domains rather than random documents, and manually audit samples. A clean billion tokens usually beats a dirty billion.

## Stage 2 — pretraining

Each training example is a sequence `x`; its label is the same sequence shifted left by one token. Cross-entropy rewards probability assigned to the actual next token. Gradient accumulation simulates a larger batch. BF16 saves memory without FP16’s narrow numeric range. AdamW updates weights; warmup prevents unstable early jumps; cosine decay gradually lowers the learning rate.

PyTorch scaled-dot-product attention automatically dispatches to FlashAttention on supported CUDA hardware. `torch.compile` fuses operations after its first, slower compilation step. DDP gives each GPU a complete model and averages gradients; launch one process per GPU with `torchrun`.

**Colab 25M smoke run:**

```bash
!python -m train.pretrain --config configs/model_25m.yaml --data artifacts/tokens --output artifacts/pretrain --wandb-project scratch-llm
```

Set `max_steps: 50` and `compile: false` for a five-minute integration test. Resume after interruption:

```bash
!python -m train.pretrain --config configs/model_25m.yaml --data artifacts/tokens --output artifacts/pretrain --resume artifacts/pretrain/step-250.pt
```

**Cloud, one or many GPUs:**

```bash
# one GPU
python -m train.pretrain --config configs/model_125m.yaml --data artifacts/tokens --output artifacts/pretrain-125m --wandb-project scratch-llm

# four GPUs on one machine
torchrun --standalone --nproc_per_node=4 -m train.pretrain --config configs/model_350m.yaml --data artifacts/tokens --output artifacts/pretrain-350m --wandb-project scratch-llm
```

Watch training loss, held-out loss, tokens/second, gradient norm, GPU utilization, and the gap between train and validation loss. A sudden spike usually means bad data, an excessive learning rate, or numerical trouble.

## Stage 3 — supervised chat fine-tuning

Pretraining teaches completion. SFT teaches conversation shape. Messages are serialized with `<|system|>`, `<|user|>`, `<|assistant|>`, tool tokens, and `<|eos|>`. Labels are `-100` outside assistant content, so user/system words provide context but do not contribute to loss. LoRA freezes base weights and learns small low-rank updates; full tuning changes everything.

**Colab:**

```bash
!python -m sft.prepare --tokenizer artifacts/tokenizer.json --output artifacts/sft/train.jsonl --samples-per-source 1000 --max-length 1024
!python -m sft.train_sft --config configs/model_25m.yaml --checkpoint artifacts/pretrain/final.pt --data artifacts/sft/train.jsonl --output artifacts/sft/adapter.pt --mode lora --epochs 1 --batch-size 2 --grad-accum 8
!python -m sft.merge_lora --config configs/model_25m.yaml --checkpoint artifacts/pretrain/final.pt --adapter artifacts/sft/adapter.pt --output artifacts/sft/model.pt
```

**Cloud:**

```bash
python -m sft.prepare --tokenizer artifacts/tokenizer.json --output artifacts/sft/train.jsonl --samples-per-source 100000 --max-length 2048
python -m sft.train_sft --config configs/model_350m.yaml --checkpoint artifacts/pretrain-350m/final.pt --data artifacts/sft/train.jsonl --output artifacts/sft/model.pt --mode full --epochs 2 --batch-size 4 --grad-accum 8
```

OpenHermes, UltraChat, and Alpaca-style examples are supported. Review each dataset’s license and quality. Mix in your own carefully reviewed conversations; decontaminate them against evaluation sets.

## Stage 4 — preference alignment

DPO compares a preferred and rejected answer. It increases the policy’s relative preference for the chosen answer while measuring change against a frozen reference model. This is simpler and more stable than a full reinforcement-learning stack. The optional reward model learns the same pairwise ranking and can select the best of several sampled answers.

**Colab:**

```bash
!python -m align.prepare_dpo --tokenizer artifacts/tokenizer.json --output artifacts/dpo/train.jsonl --samples 2000 --max-length 1024
!python -m align.dpo --config configs/model_25m.yaml --checkpoint artifacts/sft/model.pt --data artifacts/dpo/train.jsonl --output artifacts/dpo/model.pt --batch-size 1 --epochs 1
```

If SFT produced a LoRA-only file, merge it with `sft.merge_lora` before DPO. The server can also load LoRA directly with `--adapter`.

**Cloud:**

```bash
python -m align.prepare_dpo --tokenizer artifacts/tokenizer.json --output artifacts/dpo/train.jsonl --samples 100000 --max-length 2048
python -m align.dpo --config configs/model_350m.yaml --checkpoint artifacts/sft/model.pt --data artifacts/dpo/train.jsonl --output artifacts/dpo/model.pt --batch-size 4 --epochs 1 --beta 0.1
python -m align.reward_model --config configs/model_350m.yaml --checkpoint artifacts/sft/model.pt --data artifacts/dpo/train.jsonl --output artifacts/reward/model.pt
python -m align.rejection_sample --config configs/model_350m.yaml --checkpoint artifacts/dpo/model.pt --reward-checkpoint artifacts/reward/model.pt --tokenizer artifacts/tokenizer.json --prompt 'Explain why the sky is blue.'
```

“Helpful, honest, harmless” is not one scalar. Build separate held-out suites for factual uncertainty, citation faithfulness, prompt injection, privacy, bias, dangerous instructions, over-refusal, and multilingual behavior. Include safe alternatives in refusal data. Never use the reward model as the only release gate.

## Stage 5 — evaluation

Perplexity is `exp(average next-token loss)`; lower is better only when tokenizer and test data are identical. Benchmarks measure distinct capabilities but can be contaminated. Human review and task-specific product metrics remain necessary.

**Colab:**

```bash
!python -m eval.perplexity --config configs/model_25m.yaml --checkpoint artifacts/dpo/model.pt --data artifacts/tokens --max-batches 20
!pip install -q -e '.[eval]'
!python -m eval.lm_harness --config configs/model_25m.yaml --checkpoint artifacts/dpo/model.pt --tokenizer artifacts/tokenizer.json --tasks hellaswag,arc_easy --limit 100
```

**Cloud full suite:**

```bash
pip install -e '.[eval]'
python -m eval.lm_harness --config configs/model_350m.yaml --checkpoint artifacts/dpo/model.pt --tokenizer artifacts/tokenizer.json --tasks mmlu,hellaswag,arc_challenge,gsm8k,humaneval --output artifacts/eval/results.json
```

HumanEval executes generated code; use an isolated disposable machine/container. To compare with another OpenAI-compatible server, create `prompts.jsonl` with `{"prompt":"..."}` lines:

```bash
export OPENAI_API_KEY='...'
python -m eval.compare --config configs/model_25m.yaml --checkpoint artifacts/dpo/model.pt --tokenizer artifacts/tokenizer.json --prompts prompts.jsonl --other-url https://api.openai.com --other-model gpt-4.1-mini --output artifacts/eval/comparison.jsonl
```

Blind and randomize side-by-side answers before human scoring. Track win rate with confidence intervals and classify failures; a single average hides what to fix.

## Stage 6 — inference, quantization, and serving

The KV cache stores previous keys/values, making generation linear per new token rather than recomputing the prefix. Temperature controls randomness, top-k and top-p trim unlikely tokens, and repetition penalty discourages loops. The included quantizer stores linear weights as symmetric int8 or packed int4. It is portable and memory-saving, not a highly optimized CUDA kernel.

### Start PlixBi correctly

Do not serve `serve/static/` with `python -m http.server`; that starts only the HTML and causes `Failed to fetch`. Launch the UI and backend together:

On Windows, double-click `start-plixbi.cmd` or run:

```powershell
.\start-plixbi.cmd
```

The launcher finds installed Python automatically, including installations that are not on `PATH`.
The launcher opens a stable `http://127.0.0.1:8000` address when Python is available, or the standalone page as a fallback. Keeping the same address matters because browser caches are isolated by origin. PlixBi Stable (the proven SmolLM2 360M browser build) is the default; the newer Qwen2.5 0.5B engine remains an optional beta in Settings because some browsers can stall before its first parameter shard. Each engine has its own persistent browser cache. A later start still copies cached weights from disk into GPU memory; that is loading, not a second network download. Clearing browser data, private browsing, or using a different page origin can remove the cache. WebGPU and browser hardware acceleration are required.

The model picker contains five working profiles—Flash, Core, Research, Code, and Creative—powered by that one shared cached engine. Quick, Low, Medium, High, and Ultra independently change answer length and checking depth. Research and factual questions can query Wikipedia, while current weather uses Open-Meteo with a timestamp and source URL. These live lookups require internet access but transfer small text responses rather than model weights.

The PlixBi workspace keeps conversation history and preferences in browser storage. It includes conversation search, JSON history export, dark/light/system themes, accent and text-size controls, a company-managed daily message limit with a live reset countdown, drag-and-drop attachments, and local reading for text, code, CSV, JSON, Markdown, and PDF files. Quick, Low, Medium, High, and Ultra change answer length and reasoning depth while using the same cached model; they do not trigger additional downloads. File context is limited to four files and 120,000 characters per message.

On macOS or Linux:

```bash
python -m serve.launch
```

If trained artifacts exist at `artifacts/dpo/model.pt` and `artifacts/tokenizer.json`, the launcher uses the trained checkpoint. Without trained artifacts, canned API answers remain disabled and PlixBi uses its cached browser model plus a small Wikipedia lookup for straightforward factual questions.

**Colab:**

```bash
!python -m serve.inference --config configs/model_25m.yaml --checkpoint artifacts/pretrain/final.pt --adapter artifacts/sft/adapter.pt --tokenizer artifacts/tokenizer.json --prompt 'Hello! Explain transformers simply.'
!python -m model.quantize --config configs/model_25m.yaml --checkpoint artifacts/dpo/model.pt --bits 4 --output artifacts/quantized-4bit.pt
```

**Cloud server:**

```bash
python -m serve.api --config configs/model_350m.yaml --checkpoint artifacts/dpo/model.pt --tokenizer artifacts/tokenizer.json --host 0.0.0.0 --port 8000
# browser: http://SERVER:8000
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"local","messages":[{"role":"user","content":"Hello"}],"stream":false}'
```

For public deployment, put TLS/auth/rate limits and request-size limits in front of the API, isolate tenants, redact logs, add moderation appropriate to the product, and load-test concurrent KV-cache memory.

## Stage 7 — tool calling

Tool calling is learned text structure plus an external loop. The model emits JSON; ordinary code validates and executes the named tool; the result becomes another message. The calculator accepts arithmetic AST nodes. Search queries Wikipedia. The teaching code runner blocks imports and attributes and has a timeout, but it is **not a production sandbox**—production code execution needs a locked-down container or microVM with no credentials or network.

**Colab:**

```bash
!python -m tools_agent.make_sft_data --tokenizer artifacts/tokenizer.json --output artifacts/sft/tools.jsonl
# Mix tools.jsonl into the ordinary SFT JSONL before training.
!python -m tools_agent.agent --config configs/model_25m.yaml --checkpoint artifacts/dpo/model.pt --tokenizer artifacts/tokenizer.json --prompt 'Calculate 817 times 43.'
```

**Cloud:** use the same commands, but add thousands of diverse positive examples, malformed-call recovery, “do not call” negatives, multi-step traces, and adversarial tool outputs. Keep authorization in the executor—not in the model.

## Hardware and approximate cost

These are planning ranges, not quotes. Actual time depends on sequence length, utilization, data pipeline, checkpoint frequency, GPU, and token budget. A useful first target is roughly 20 high-quality training tokens per parameter; small experiments can use far less.

| Size | Practical training target | Suggested hardware | Rough end-to-end compute |
|---|---:|---|---:|
| 25M | 50M smoke / 0.5B serious | Colab T4/L4 or 1×24GB GPU | free smoke; roughly $5–$30 serious |
| 125M | 2–3B tokens | 1×A100 40/80GB | roughly $30–$100 |
| 350M | 7–10B tokens | 1–4×A100/H100 | roughly $150–$600 |
| 1B | 20–30B tokens | 4–8×H100 80GB | roughly $1,000–$4,000 |

As of November 1, 2026, Lambda lists examples around $1.99/GPU-hour for A100 40GB and $3.29–$4.29/GPU-hour for H100 variants; prices and availability change, and storage/egress/tax may be extra. Check the current [Lambda instance table](https://lambda.ai/instances) or your provider before budgeting. Google Cloud notes that VM, disk, and network costs can be additional and that spot pricing is dynamic; see [Google GPU pricing](https://cloud.google.com/products/compute/gpus-pricing).

Memory during AdamW pretraining is much larger than checkpoint size because weights, gradients, and optimizer states coexist. DDP replicates all of them. The included DDP path is ideal through roughly 1B on large-memory GPUs; beyond that, add FSDP/ZeRO, activation checkpointing, sequence packing, and distributed checkpointing.

## Roadmap from 25M to 1B+

1. **Prove correctness at 25M.** Overfit one batch, make cached logits match full logits, resume exactly, and inspect generations every checkpoint.
2. **Build a data scoreboard.** Record source, license, language, quality score, dedup cluster, and contamination flags. Run ablations on 25M rather than guessing mixture weights.
3. **Train 125M as the pipeline canary.** Measure tokens/second and scaling efficiency. Profile input stalls and attention kernels. Do not buy a large run until loss curves are predictable.
4. **Earn the 350M run.** Freeze tokenizer and validation sets, run learning-rate/batch-size sweeps, evaluate checkpoints, and choose by capability—not training loss alone.
5. **Prepare 1B infrastructure.** Add FSDP/ZeRO, activation checkpointing, sharded optimizer/checkpoints, resumable streaming data, node-failure recovery, and automated eval jobs.
6. **Compete through specialization.** A 1B general model will not beat frontier assistants broadly. It can beat much larger models on a narrow product domain through licensed high-signal data, retrieval/tools, constrained outputs, low latency, and relentless error-driven evaluation.
7. **Scale only after evidence.** Fit scaling curves from 25M/125M/350M loss and downstream scores. Spend the 1B budget where the curve predicts product value.

## Release checklist

- Unit tests pass; cached and uncached decoding agree.
- Dataset licenses, removals, provenance, privacy, and benchmark contamination are reviewed.
- Training can resume from a killed job; validation and W&B curves are archived.
- Safety, factuality, tool authorization, prompt injection, and over-refusal suites meet written thresholds.
- Quantized and full models are compared for quality regression.
- API auth, isolation, rate limits, observability, rollback, and incident response are ready.

The strongest competitive advantage is a fast experimental loop: curated data → small controlled run → diagnostic evaluation → targeted fix. Model size amplifies that loop; it does not replace it.

