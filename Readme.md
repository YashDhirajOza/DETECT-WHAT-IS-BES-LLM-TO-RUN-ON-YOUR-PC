<p align="center"><img src="docs/banner.svg" alt="Which LLM fits your PC? Stop guessing, measure the space." width="100%"></p>

You found a model everyone is talking about. You downloaded 40 GB. It does not fit.

This script checks your GPU, RAM and disk first, and tells you the biggest local model you can comfortably run.

```text
--- GPU (NVIDIA) ---
  - 8 GB sample GPU: 8.00 GB total | 7.20 GB free

--- Recommendation (Q4_K_M (Balanced, Recommended default)) ---
Memory source: GPU VRAM (free)
Usable memory: 7.20 GB

  4K context      : ~9.7B params  (e.g., Llama 3.1 8B / Qwen 2.5 7B)
  16K context     : ~7.7B params  (e.g., Llama 3.2 3B / Phi-3.5 Mini)
  32K context     : ~5.0B params  (e.g., Llama 3.2 3B / Phi-3.5 Mini)
```

*Sample output for a PC with an 8 GB graphics card.*

## The maths, on one napkin

```text
  7.2 GB   free memory
- 1.0 GB   the framework needs room too
- 0.4 GB   conversation memory (0.1 GB per 1K tokens, 4K context)
= 5.8 GB   left for the model

  5.8 GB / 0.6 bytes per parameter (Q4) = about 9.7 billion parameters
```

That is the whole trick. A longer conversation leaves less room for the model, which is why the 32K line is smaller.

| Quantization | Bytes per parameter | In plain words |
|---|---:|---|
| `q4_k_m` | 0.6 | Small, good quality. The default |
| `q5_k_m` | 0.75 | A bit better, a bit bigger |
| `q8_0` | 1.0 | Nearly lossless |
| `fp16` | 2.0 | Full size |

**No NVIDIA card?** It uses about 75% of free memory on Apple Silicon, and about 50% of free RAM elsewhere.

## Run it

```bash
pip install -r requirements.txt
python main.py
```

| Try | To |
|---|---|
| `python main.py --quant q8_0` | plan for a different quantization |
| `python main.py --context 8,64,128` | test longer conversations, in K tokens |
| `python main.py --json` | feed another program |
| `python main.py --save report.txt` | keep the report |

> [!WARNING]
> **Known issue:** the model list was refreshed on 11 August 2026 in a new format that `main.py` cannot read yet, so it stops with `KeyError: 'min_params_billion'`. Until that is fixed, use the original list:
> ```bash
> git show e2106b1:models_catalog.json > original.json
> python main.py --catalog original.json
> ```

## A list that updates itself

New models appear every week. A GitHub Action wakes up each Tuesday, asks Hugging Face what is popular in each size class, and proposes an update to `models_catalog.json`.

These are estimates. Your runtime, drivers and forty open browser tabs also want memory.

Made by [Yash Oza](https://github.com/YashDhirajOza).
