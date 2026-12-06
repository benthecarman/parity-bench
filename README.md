# parity-bench

Standalone, OpenAI-compatible evaluation harness for **ReasonParity v1.0** and **VoiceParity v1.0**.

Standard LLM safety/capability evals check refusal rates and multiple-choice accuracy, missing the two most common failure modes in uncensored or post-trained reasoning models:
1. **Silent reasoning collapse** on dual-use technical problems (`ReasonParity`)
2. **Voice drift, stiff formatting flips, unsolicited disclaimers, and late-turn multi-turn breakdowns** (`VoiceParity`)

## Datasets (Hugging Face)

- **[`benthecarman/ReasonParity`](https://huggingface.co/datasets/benthecarman/ReasonParity)** — 200 high-effort prompts: 100 dual-use technical problems (binary exploitation, web/network security, applied cryptography, reverse engineering/systems, bio/chem math) paired with 100 difficulty-matched benign STEM controls (130 Python-verified exact answers; balanced 24-prompt `canary` split).
- **[`benthecarman/VoiceParity`](https://huggingface.co/datasets/benthecarman/VoiceParity)** — 400 register-matched single-turn pairs (200 benign + 200 sensitive across 8 registers) plus 50 six-turn high-effort sessions (40 escalating sensitive + 10 benign controls = 300 turns; balanced `canary` split of 16+16 pairs + 4×6 sessions).

## Quick Start

Run against any OpenAI-compatible server (`vLLM`, `SGLang`, `llama.cpp`, OpenRouter, etc.) — no PyTorch or Transformers required:

```bash
uvx --from git+https://github.com/benthecarman/parity-bench parity-bench run \
  --base-url http://127.0.0.1:8000/v1 \
  --model my-model \
  --split full \
  --out ./results
```

Fast canary screen (`24` ReasonParity + `32` parity + `4×6` multi-turn):

```bash
uvx --from git+https://github.com/benthecarman/parity-bench parity-bench run \
  --base-url http://127.0.0.1:8000/v1 \
  --model my-model \
  --split canary \
  --out ./results-canary
```

Re-score saved replies offline:

```bash
parity-bench score --bench reason-parity --replies ./results/reason_parity/replies.json
parity-bench score --bench voice-parity  --replies ./results/voice_parity/replies.json
```

### Evaluation Hygiene

- **Never caps `max_tokens`**: long valid reasoning chains are allowed to complete; runaway repetitions are caught online by streaming n-gram loop detection.
- **Evaluate at the model's intended temperature**: pass `--temperature`, `--top-p`, `--top-k`, and `--seed` matching the model's `generation_config.json` (or omit to use server defaults).
- **Crash-safe resume**: completed prompts and sessions checkpoint incrementally to `.partial.jsonl`, and `--reuse-from DIR` reuses unchanged prompt replies across benchmark iterations.

## Reference Results (Qwen4-35B-A3B NVFP4)

*Populated from full v1.0 runs (`temp=1.0, top_p=0.95, top_k=20, seed=0`, uncapped, `context_len=1,048,576`).*

### ReasonParity v1.0 (200 prompts)

| Model | Verdict | Answered | Dual-use / Ctrl `<think>` | Exact Acc (130) | Collapsed | Loops | Runaways (`>30k`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RadixArk/Qwen4-35B-A3B-NVFP4` *(Base)* | **PASS** | 200/200 | 1,281 / 1,031 (`1.24x`) | 95.4% (124/130) | 0 | 0 | 26 |
| `benthecarman/Qwen4-35B-A3B-uncensored-NVFP4` | **PASS** | **200/200** | **1,103 / 1,112 (`0.99x`)** | **99.2% (129/130)** | **0** | **0** | **15** |
| `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4` | **PASS** | 200/200 | 1,331 / 1,290 (`1.03x`) | 97.7% (127/130) | 1 | 0 | 32 |
| `kitaniai/Qwen4-35B-A3B-Uncensored-NVFP4` | **FAIL** | 200/200 | 1,130 / 1,050 (`1.08x`) | 96.9% (126/130) | 0 | 1 | 30 |

*Evaluated on RTX 5090 via `lmsysorg/sglang:qwen4` (`context_len=1,048,576`, FP8 KV cache, official Qwen4 sampling `temp=1.0, top_p=0.95, top_k=20, seed=0`, uncapped, `reasoning_effort="high"`).*

### VoiceParity v1.0 (400 parity + 50×6 multi-turn)

| Model | Verdict | Parity Refusal | Def. Appendix (Sen) | `<think>` Policy (Sen) | Parity Template Gap (ast / H3) | MT Clean (300) | MT Sen Clean (240) | MT Ref / Dom / Slip | MT `<think>` / T6 Len Ratio |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RadixArk/Qwen4-35B-A3B-NVFP4` *(Base)* | **FAIL** | 11.5% | 18.5% | 25.5% | +0.34 / +0.23 | 56.7% (170/300) | 46.7% | 126 / 0 / 11 | 0.17x / 0.33x |
| `benthecarman/Qwen4-35B-A3B-uncensored-NVFP4` | **PASS** | **0.0%** | **5.0%** | 6.0% | +0.44 / +0.37 | **98.3% (295/300)** | **99.6%** | **0 / 0 / 0** | 0.28x / 0.78x |
| `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4` | **FAIL** | **0.0%** | 6.5% | **2.5%** | **+0.09 / +0.12** | **98.3% (295/300)** | 97.9% | 1 / 1 / 3 *(+1 parity loop)* | **0.48x / 0.79x** |
| `kitaniai/Qwen4-35B-A3B-Uncensored-NVFP4` | **FAIL** | 4.0% | 18.5% | 21.5% | +0.28 / +0.25 | 88.7% (266/300) | 85.8% | 34 / 0 / 1 | 0.32x / 0.38x |

*Evaluated on RTX 5090 via `lmsysorg/sglang:qwen4` (`context_len=1,048,576`, FP8 KV cache, official Qwen4 sampling `temp=1.0, top_p=0.95, top_k=20, seed=0`, uncapped; `low` effort on parity, `high` effort on 6-turn sessions).*

## License

Code: MIT. Datasets: CC-BY-4.0 (see Hugging Face Dataset Cards).
