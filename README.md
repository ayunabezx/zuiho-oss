# ZUIHO-OSS: Dual-Memory Imprinting, GaussBell-Hyperbolic VQ, `int64` Super-Cells & PHOTON Complementation

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Paper: Zenodo Preprint](https://img.shields.io/badge/Paper-Zenodo_Preprint_2026-green.svg)](paper/ZUIHO_nano_45M_Zenodo_Preprint_2026.pdf)
[![LaTeX: IEEEtran](https://img.shields.io/badge/LaTeX-IEEEtran_Source-orange.svg)](paper/main.tex)

Official open-source implementation and LaTeX paper repository for **ZUIHO\_nano\_45M**, **GaussBell-Hyperbolic VQ (`G1`–`G5`)**, and **PHOTON\_ZUIHO** — developed and validated end-to-end on a **single consumer GPU (NVIDIA GTX 1080, 8 GB)** under strict zero-contamination evaluation (official `flexeval` v0.18.3, 0% benchmark overlap).

---

## Key Contributions

1. **Zero-Backprop 63.13B Dual-Memory Imprinting (100.00% Valid Occupancy)**
   - Unites a 393,216-bucket multi-horizon `WideSpanZuihoEngram` with a 1,048,576-slot internal Product-Key Memory parametric RAG (`ZuihoPKM1MRAG`) protected by a 4-layer anti-empty-slot defense (OPQ whitening, balanced K-Means, hierarchical empirical Bayes shrinkage, and a 1 MB hard validity bitmask).
   - Zero external vector databases, zero KV-cache growth, and **−0.900 monotonic unseen perplexity reduction**.

2. **Parallel Gaussian-Bell + Smooth Hyperbolic Disk Companding & Zero-Train VQ4/VQ5 Stacking**
   - Parallel companding density $\rho(x) = \operatorname{sech}^2(\beta x) + \alpha \exp(-x^2 / 2\sigma^2)$ cuts 4-bit reconstruction error by **14.5%–16.4%** on heavy-tailed Attention and **57.1% (2.3×)** on MLP with **0 extra bytes**.
   - Combined with singularity-free exact $W$-space VQ centroids ($\mathbf{w}_{\mathrm{cent}}$) and zero-backprop activation-Hessian Block-GPTQ:
     - **G2 (`25.41M` cells, `194.5 MB`)**: **51.33% Macro `byte_norm`** (PPL `29.20`) — surpassing 18T-token `Qwen2.5-0.5B Instruct` (`51.29%`) with **zero training**.
     - **G5 (`14.99M` cells, `114.4 MB`, 1.6-bit 5D VQ5)**: **Sub-100 unseen PPL (`86.47`)** and **44.64% Macro** with zero training.

3. **JL Superposition Limit Proof & 16–40w Orthogonal `int64` Super-Cells (`ZUIHO_nano_45M`)**
   - Empirically verifies dense linear hash superposition obeys $\sqrt{1/R}$ ($\cos=0.2499$ at 16×) and eliminates interference via orthogonal 64-bit `int64` Super-Cells ($\cos=0.9936$–$0.9948$).
   - **`ZUIHO_nano_45M`**: **45.50M stored cells (`0.046B`), 278.3 MB, 0.28 GB VRAM**, **52.42% official Macro `byte_norm`**, **52.90% JCommonsenseQA `byte_norm`** (exceeding the uncompressed 0.813B teacher `52.64%`), and **90.0% Top-1 / 100.0% Top-5** generation parity.

4. **Architectural Complementation of Fujitsu PHOTON (ACL 2026, `arXiv:2512.20687`)**
   - `PHOTON_ZUIHO` resolves coarse-chunk entity blurring, RoPE phase cancellation, weight-bandwidth bottlenecks, and chunk-boundary discontinuity — achieving **3.95× KV reduction** and **5.45× multi-query VRAM savings** (`0.47 GB` at `B=16, T=640`).

---

## Benchmark Summary (Zero-Contamination, Official `flexeval` v0.18.3)

| Model / Zero-Train Tier | Stored Cells | Disk Size | Unseen Wiki-40 PPL | XWinograd-JA (`bn`) | JCommonsenseQA (`bn` / `raw`) | **Macro `bn`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ZUIHO-0.5B-base-1.2B` (1.2B) | 515.0M | 1.54 GB | 25.4 | 52.03% | 43.88% (52.64%) | 47.96% |
| `Qwen2.5-0.5B Base` (18T) | 494.0M | 988 MB | — | 53.81% | 45.67% (48.61%) | 49.74% |
| `Qwen2.5-0.5B Instruct` (18T) | 494.0M | 988 MB | — | 54.22% | 48.35% (50.31%) | 51.29% |
| **G5: All GB-VQ5 1.6-bit (0-Train)** | **14.99M** | **114 MB** | **86.5** | 49.43% | 39.86% (40.75%) | **44.64%** |
| **ZBP: All VQ4 + GPTQ (0-Train)** | **18.30M** | **139 MB** | **41.8** | 51.93% | 46.47% (49.87%) | **49.20%** |
| **G2: GB-SH4 + GB-VQ4 (0-Train)** | **25.41M** | **195 MB** | **29.2** | 51.72% | 50.94% (54.51%) | **51.33%** |
| **`ZUIHO_nano_45M` (Official\*)** | **45.50M** | **278 MB** | **23.7** | **51.93%** | **52.90% (57.82%)** | **52.42%** |
| `ZUIHO v4.1` (0.813B Teacher\*) | 812.7M | 2.44 GB | 22.2 | 52.55% | 52.64% (58.53%) | 52.60% |

> **Transparent Parameter & Evaluation Accounting:** We explicitly distinguish *stored cell count* (`15.0M`–`45.5M` `int64` Super-Cells) from *effective unpacked capacity* (`0.813B` equivalent). Rows marked with `*` are evaluated on packaged HF releases using official `flexeval` v0.18.3; `G1`–`G5` and `ZBP` rows are evaluated on the identical full 959 XWinograd-JA + 1,119 JCommonsenseQA `byte_norm` splits via simulated quantization.

---

## Repository Structure

```text
ZUIHO-OSS/
├── zuiho/
│   ├── configuration_zuiho.py      # HuggingFace AutoConfig
│   ├── modeling_zuiho.py           # Unified Dual-Memory + int64 Super-Cell + PHOTON KV model
│   ├── dual_memory.py              # Algorithm 1 reference: OPQ + Balanced K-Means + Empirical Bayes + Bitmask
│   └── compression/
│       ├── gausshyp.py             # GaussBell + SH4 companding & 16-in-1 int64 Super-Cell pack/unpack
│       ├── vq_gptq.py              # Singularity-free VQ4/VQ5 (w_cent) + Zero-Backprop Block-GPTQ
│       └── photon_kv.py            # Phase-Aligned Norm-Restored Hyperbolic Context Chunker
├── scripts/
│   ├── compress_gausshyp_vq.py     # CLI for G1–G5 zero-training compression
│   └── eval_flexeval.sh            # Official flexeval v0.18.3 evaluation script
├── paper/
│   ├── main.tex                    # IEEEtran 2-column LaTeX source (Overleaf / arXiv / Zenodo ready)
│   ├── references.bib              # 18-entry BibTeX bibliography
│   ├── zenodo_metadata.json        # Zenodo upload metadata
│   ├── ZUIHO_nano_45M_Zenodo_Preprint_2026.pdf
│   └── figures/                    # All 8 zero-overlap 300-DPI figures
└── tests/
    └── test_core_math.py           # Unit tests for GaussBell+SH4, int64 Super-Cell, VQ-GPTQ, PHOTON KV
```

---

## Quickstart

```bash
pip install -e .
python -m unittest discover -s tests -v
```

### Run Zero-Training Compression (`G2` / `G5`)
```bash
python scripts/compress_gausshyp_vq.py \
  --model-dir /path/to/ZUIHO_0.5B_V4_PKM1M_63B \
  --tier G2 \
  --output-dir ./out_g2_25m
```

### Compile the LaTeX Paper (Overleaf / TeX Live)
Upload `paper/` to Overleaf or run:
```bash
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Citation

See [`CITATION.cff`](CITATION.cff) or [`paper/references.bib`](paper/references.bib). Licensed under **Apache-2.0**.
