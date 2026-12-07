# LLM Project — Empirical Study of LoRA (Low-Rank Adaptation)

A from-scratch PyTorch implementation and experimental study of **LoRA: Low-Rank Adaptation of Large Language Models** (*Hu et al., 2021*), evaluating how low-rank adaptation behaves across **in-paper baselines** and **more complex out-of-paper tasks** for both **encoder (`roberta-base`)** and **decoder (`GPT-2` / `GPT-2 Medium`)** Transformer architectures.

---

## Project Overview

LoRA freezes the pretrained weight matrices $W_0 \in \mathbb{R}^{d \times k}$ and injects trainable low-rank decomposition matrices $A \in \mathbb{R}^{r \times k}$ and $B \in \mathbb{R}^{d \times r}$ with $r \ll \min(d, k)$:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x$$

At inference time, the adapter can be merged directly into the base weights ($W = W_0 + \frac{\alpha}{r} B A$), introducing **zero additional inference latency**.

### Research Questions

Across each model and dataset pair, we investigate three main axes:

1. **Rank Effect Analysis:** How do validation performance, perplexity/BLEU, and peak GPU memory scale across ranks compared to Full Fine-Tuning? Does the low-rank hypothesis still hold on higher-complexity tasks?
2. **Which Weights to Adapt:** Under a matched LoRA parameter budget, how does adapting attention projections ($\{W_q, W_v\}$ or $\{W_q, W_k, W_v, W_o\}$) compare against MLP layers ($\{W_{\text{in}}, W_{\text{out}}\}$) or all linear layers?
3. **Singular Vector & Subspace Analysis (Paper Sections 7.2 & 7.3):**
   - Normalized Grassmann subspace similarity $\phi(A_1, A_2, i, j) = \frac{\|U_{A_1}^{i\top} U_{A_2}^j\|_F^2}{\min(i, j)}$ across **ranks**, **random seeds**, and **datasets**.
   - Singular value spectrum decay and **effective rank** across Transformer layers.
   - Alignment and **amplification factor** of $\Delta W$ relative to the pretrained weight matrix $W_0$.

### Overall Experimental Design

| Track | Backbone | In-Paper Baseline | Complex Out-of-Paper Stress Tests |
| :--- | :--- | :--- | :--- |
| **Encoder** | `roberta-base` | `GLUE-MNLI` (3-class NLI) | `BANKING77` (77-class intent classification), `LEDGAR` (100-class legal clauses) |
| **Decoder** | `gpt2` / `gpt2-medium` | `E2E NLG` (data-to-text, BLEU) | `Stanford Alpaca` (instruction following), `WikiSQL` (Text-to-SQL) |

---

## Repository Structure

```text
LLM_project/
├── README.md
├── lora_master_study.ipynb                    # Unified Encoder + Decoder master notebook (all 6 tasks: 3 Encoder + 3 Decoder)
└── notebooks/                                 # Individual executed notebooks (with saved Colab outputs & plots)
    ├── roberta_mnli_banking77_lora.ipynb
    ├── roberta_mnli_ledgar_lora.ipynb         # Executed RoBERTa (MNLI + LEDGAR 100-class legal clauses)
    ├── llmgpt2.ipynb                          # Unified GPT-2 (E2E, WikiSQL, Alpaca) with full Table 5 + MLP suite
    ├── gpt2_e2e_wikisql_lora.ipynb
    ├── LLM(GPTE2E).ipynb
    └── LLM(GPTAlpaca).ipynb
```

| File | Track & Model | Datasets | Analyses |
| :--- | :--- | :--- | :--- |
| [`lora_master_study.ipynb`](./lora_master_study.ipynb) | **Unified Master** (`roberta-base` + `gpt2`) | `MNLI`, `BANKING77`, `LEDGAR`, `E2E`, `WikiSQL`, `Alpaca` | Single Colab-ready notebook unifying all **6 tasks** (3 Encoder + 3 Decoder) under one protocol (fixed $\alpha=32$, `lr=4e-4`, full Table 5 + MLP 9-config suite, split-by-model plots, 12-layer SVD & $W_0$ amplification, zero-latency merge check, Google Drive / disk cache) |
| [`notebooks/roberta_mnli_banking77_lora.ipynb`](./notebooks/roberta_mnli_banking77_lora.ipynb) | Encoder (`roberta-base`) | `GLUE-MNLI`, `BANKING77` | Executed Colab run: rank sweep vs. Full FT, Attention vs. MLP (~300K budget), 12-layer SVD/subspace analysis, weight-merging latency & qualitative checks |
| [`notebooks/roberta_mnli_ledgar_lora.ipynb`](./notebooks/roberta_mnli_ledgar_lora.ipynb) | Encoder (`roberta-base`) | `GLUE-MNLI`, `LEDGAR` | Executed Colab run: rank sweep vs. Full FT on 100-class imbalanced legal clauses (LoRA boosts Macro-F1 by +9.4 points over Full FT while cutting VRAM by 43%) |
| [`notebooks/llmgpt2.ipynb`](./notebooks/llmgpt2.ipynb) | Decoder (`gpt2`) | `E2E`, `WikiSQL`, `Alpaca` | Executed unified GPT-2 Colab run: fixed $\alpha=32$, rank sweep vs. Full FT, **full Table 5 + MLP (9 configs)**, Layer-6 SVD & $W_0$ amplification, and 3-way cross-dataset SVD heatmaps |
| [`notebooks/gpt2_e2e_wikisql_lora.ipynb`](./notebooks/gpt2_e2e_wikisql_lora.ipynb) | Decoder (`gpt2`) | `E2E NLG`, `WikiSQL` | Executed Colab run mirroring the Encoder notebook: rank sweep vs. Full FT (+ 9-epoch control), Attention vs. MLP (~300K budget), 12-layer SVD/subspace & $W_0$ amplification, latency & qualitative checks |
| [`notebooks/LLM(GPTE2E).ipynb`](./notebooks/LLM(GPTE2E).ipynb) | Decoder (`gpt2-medium`) | `E2E NLG` | Executed Colab run: `gpt2-medium` beam-search BLEU-4 reproduction (`r ∈ {1..64}`), SVD & $W_0$ amplification (Layer 12) |
| [`notebooks/LLM(GPTAlpaca).ipynb`](./notebooks/LLM(GPTAlpaca).ipynb) | Decoder (`gpt2`) | `Stanford Alpaca` | Executed Colab run: `gpt2` instruction-tuning weight-target comparison & rank sweep (`r ∈ {1..64}`), SVD & $W_0$ amplification (Layer 6) |

---

## Key Findings — Encoder Track (`roberta-base`: GLUE-MNLI & BANKING77)

### 1. Rank Effect Analysis ($W_q, W_v$, $\alpha = 2r$)

| Configuration | LoRA Params | MNLI Val Acc | MNLI VRAM | BANKING77 Val Acc | BANKING77 VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Fine-Tuning** | 125M (all) | **81.40%** | 4,131 MB | 89.61% | 2,741 MB |
| **LoRA $r=1$** | 36.9K | 77.25% | 2,691 MB | 90.00% | 1,547 MB |
| **LoRA $r=2$** | 73.7K | 78.10% | 2,691 MB | 90.19% | 1,547 MB |
| **LoRA $r=4$** | 147.5K | 78.50% | 2,693 MB | 90.58% | 1,549 MB |
| **LoRA $r=8$** | 294.9K | 79.85% | 2,695 MB | 90.78% | 1,551 MB |
| **LoRA $r=16$** | 589.8K | 79.65% | 2,701 MB | 90.65% | 1,556 MB |
| **LoRA $r=32$** | 1.18M | 80.10% | 2,712 MB | **90.97%** | 1,565 MB |

- On **GLUE-MNLI**, LoRA recovers ~98% of Full Fine-Tuning accuracy by $r=8$ while cutting peak VRAM by **~35%**.
- On **BANKING77 (77 classes)**, LoRA **outperforms Full Fine-Tuning at every rank** (even $r=1$ with only 36.9K adapter parameters) while cutting peak VRAM by **~43%**.
- On **LEDGAR (100 imbalanced legal clauses, [`notebooks/roberta_mnli_ledgar_lora.ipynb`](./notebooks/roberta_mnli_ledgar_lora.ipynb))**, LoRA outperforms Full FT at every rank (**74.94%–75.71% Acc** vs. **73.77%**) and dramatically improves **Macro-F1** from **54.87% (Full FT)** to **64.24% ($r=4$)** (**+9.4 points**), showing strong regularization on rare classes while cutting VRAM by **~43%** (2,742 MB → 1,549 MB).

### 2. Which Weights to Adapt (Matched $\sim 300\text{K}$ Budget)

| Adapted Modules | Rank | LoRA Params | MNLI Val Acc | BANKING77 Val Acc |
| :--- | :---: | :---: | :---: | :---: |
| `Attn {Wq, Wv}` | 8 | 294.9K | **79.85%** | 90.78% |
| `All-Attn {Wq, Wk, Wv, Wo}` | 4 | 294.9K | 79.80% | 90.91% |
| `MLP-Only {Win, Wout}` | 3 | 276.5K | 78.95% | **91.36%** |
| `Attn + MLP (All Linear)` | 2 | 331.8K | 79.25% | 90.91% |

- Attention adaptation leads slightly on **MNLI**, whereas **MLP-only adaptation** achieves the highest accuracy on **BANKING77** (**91.36%**).

### 3. SVD, Subspace Overlap & Weight Merging

- **Low effective rank:** Even at $r=32$, the spectral-entropy effective rank of $\Delta W$ collapses to **~2.7 on $W_q$** and **~4.0–4.3 on $W_v$** for both tasks.
- **Task-specific subspaces:** Cross-rank and cross-seed overlaps exceed the random baseline ($8/768 \approx 0.010$), while cross-dataset overlap (MNLI vs. BANKING77) is near-orthogonal ($\phi(8,8) = 0.043$ on $W_q$, $0.026$ on $W_v$).
- **Amplification vs. $W_0$:** **~6.0–6.5×** at $r=4$ and **~4.0–4.2×** at $r=8$.
- **Zero-overhead merging:** Merged weights match unmerged logits within **$4.65 \times 10^{-6}$** max diff and cut single-sample latency from **17.78 ms → 10.02 ms** (+77.4% overhead eliminated).

---

## Key Findings — Unified Decoder Track (`notebooks/llmgpt2.ipynb`: `gpt2`, Fixed $\alpha = 32$)

Using fixed $\alpha = 32$ (Hu et al. Section 4.1) and the **full Table 5 + MLP 9-config suite** (~295K budget) on `E2E` (6k train), `WikiSQL` (6k train), and `Alpaca` (4k train):

| Configuration (~295K Budget) | E2E BLEU-4 | WikiSQL LF Acc (%) | Alpaca Val PPL (↓) |
| :--- | :---: | :---: | :---: |
| **Full Fine-Tuning** (124M) | **69.17** | **57.60%** | **8.53** |
| `Only Wq (r=16)` | 52.31 | 31.00% | 9.57 |
| `Only Wk (r=16)` | 53.45 | 26.60% | 9.56 |
| `Only Wv (r=16)` | 59.11 | 37.60% | 8.99 |
| `Only Wo (r=16)` | 60.00 | 37.20% | 9.03 |
| `Attn {Wq,Wk} (r=8)` | 58.19 | 34.60% | 9.37 |
| `Attn {Wq,Wv} (r=8)` | 62.44 | 42.20% | 8.84 |
| `All-Attn {Wq,Wk,Wv,Wo} (r=4)` | 65.73 | 47.60% | 8.72 |
| `MLP-Only {Win,Wout} (r=3)` | 68.66 | 50.80% | 8.66 |
| **`Attn+MLP All-Linear (r=2)`** | **69.13** | **57.20%** | **8.57** |

- **Takeaway:** Under fixed $\alpha=32$, spreading the same ~300K budget across **all linear layers (`Attn+MLP`, $r=2$)** virtually matches Full Fine-Tuning across **all three** decoder tasks (**69.13 vs. 69.17** BLEU on E2E, **57.20% vs. 57.60%** LF Acc on WikiSQL, **8.57 vs. 8.53** PPL on Alpaca), while single-matrix attention adapters (`Wq`, `Wk`) trail far behind.

---

## Key Findings — Decoder Track (`gpt2`: E2E NLG & WikiSQL)

From [`notebooks/gpt2_e2e_wikisql_lora.ipynb`](./notebooks/gpt2_e2e_wikisql_lora.ipynb) (mirroring the `roberta-base` protocol: 3 epochs, $\alpha = 2r$, `lr=4e-4` for LoRA vs. `lr=5e-5` for Full FT):

### 1. Rank Effect Analysis ($W_q, W_v$) vs. Full Fine-Tuning

| Configuration | LoRA Params | E2E BLEU | E2E (% of FT) | E2E VRAM | WikiSQL LF Acc | WikiSQL (% of FT) | WikiSQL VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Fine-Tuning** | 124M (all) | **69.02** | 100.0% | 4,128 MB | **63.50%** | 100.0% | 8,689 MB |
| **LoRA $r=1$** | 36.9K | 52.94 | 76.7% | 3,059 MB | 33.60% | 52.9% | 7,394 MB |
| **LoRA $r=2$** | 73.7K | 54.56 | 79.0% | 3,060 MB | 38.50% | 60.6% | 7,395 MB |
| **LoRA $r=4$** | 147.5K | 58.05 | 84.1% | 3,061 MB | 41.70% | 65.7% | 7,396 MB |
| **LoRA $r=8$** | 294.9K | 62.79 | 91.0% | 3,063 MB | 45.00% | 70.9% | 7,399 MB |
| **LoRA $r=16$** | 589.8K | 65.04 | 94.2% | 3,068 MB | 46.90% | 73.9% | 7,405 MB |
| **LoRA $r=32$** | 1.18M | 68.62 | 99.4% | 3,077 MB | 53.00% | 83.5% | 7,417 MB |

- **Task complexity gap:** At 3 epochs, LoRA $r=32$ reaches **99.4%** of Full FT on E2E NLG (**68.62** vs. 69.02 BLEU) while cutting VRAM by ~26%, whereas on **WikiSQL** (exact logical-form SQL generation) the gap to Full FT remains wider (**53.00%** vs. 63.50%, 83.5% of FT).
- **Training-step control (E2E, 9 epochs):** Extending training from 3 → 9 epochs raises LoRA $r=1$ from 52.94 → **60.58 BLEU** and pushes LoRA $r=8$ from 62.79 → **69.95 BLEU** (exceeding Full FT's 69.02).

### 2. Which Weights to Adapt (Matched $\sim 300\text{K}$ Budget)

| Adapted Modules | Rank | LoRA Params | E2E BLEU | WikiSQL LF Acc |
| :--- | :---: | :---: | :---: | :---: |
| `Attn {Wq, Wv}` | 8 | 294.9K | 62.79 | 45.00% |
| `All-Attn {Wq, Wk, Wv, Wo}` | 4 | 294.9K | 64.21 | 46.60% |
| `MLP-Only {Win, Wout}` | 3 | 276.5K | 65.82 | 47.10% |
| `Attn + MLP (All Linear)` | 2 | 331.8K | **67.78** | **49.90%** |

- Spreading the budget across **all linear layers (`Attn + MLP`, $r=2$)** wins clearly on both E2E (**67.78 BLEU**, 98.2% of FT) and WikiSQL (**49.90% LF Acc**, 78.6% of FT), outperforming `Attn {Wq, Wv}` ($r=8$) by **+5.0 BLEU** and **+4.9% LF Acc**.

### 3. 12-Layer SVD, Subspace Overlap & Weight Merging

- **Strong cross-rank & cross-seed alignment:** Mean top-1 cross-rank similarity ($r=8$ vs. $r=32$) reaches **0.786 ($W_q$) / 0.822 ($W_v$)** on E2E and **0.688 ($W_q$) / 0.697 ($W_v$)** on WikiSQL; cross-dataset overlap (E2E vs. WikiSQL) is near-orthogonal (**0.092** on $W_q$, **0.043** on $W_v$).
- **Low effective rank:** $\Delta W_{r=32}$ collapses to an effective rank of **~3.2 ($W_q$)** and **~3.0 ($W_v$)** on both datasets.
- **Amplification vs. $W_0$ (all layers):** **7.10×** (E2E) / **6.31×** (WikiSQL) at $r=4$; **4.66× / 4.15×** at $r=8$; **1.81× / 1.73×** at $r=32$.
- **Zero-overhead merging:** Merged weights match unmerged logits within **$2.37 \times 10^{-4}$** max diff and reduce single-sample latency from **18.74 ms → 10.86 ms** (+72.6% overhead eliminated).

---

## Key Findings — Decoder Track (`gpt2-medium` E2E NLG & `gpt2` Stanford Alpaca)

### 1. Rank Effect Analysis (`q+v`)

| Rank $r$ | E2E (`gpt2-medium`, $\alpha=32$) Params | E2E Val PPL | E2E Test BLEU-4 | Alpaca (`gpt2`, $\alpha=16$) Params | Alpaca Val Loss | Alpaca Val PPL |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 98.3K (0.03%) | 3.698 | 63.45 | 36.9K (0.03%) | 2.2122 | 9.136 |
| **2** | 196.6K (0.06%) | 3.624 | 63.06 | 73.7K (0.06%) | 2.2042 | 9.063 |
| **4** | 393.2K (0.11%) | 3.588 | 63.37 | 147.5K (0.12%) | 2.2011 | 9.035 |
| **8** | 786.4K (0.22%) | 3.567 | 63.95 | 294.9K (0.24%) | 2.2021 | 9.044 |
| **16** | 1.57M (0.44%) | 3.548 | **64.36** | 589.8K (0.47%) | **2.1999** | **9.024** |
| **64** | 6.29M (1.74%) | **3.538** | 63.55 | 2.36M (1.86%) | 2.2007 | 9.032 |

- On both **E2E NLG** and **Alpaca**, low ranks ($r = 1\text{–}4$) already capture nearly all gains; performance peaks around $r = 16$ and plateaus or slightly degrades in BLEU at $r = 64$.

### 2. Which Weights to Adapt (Matched Parameter Budget)

* **Stanford Alpaca (`gpt2`, ~147K budget, except MLP 92K):**
  * **Best:** `mlp_fc + mlp_proj` ($r=1$, 92.2K params) → **Val Loss 2.1736 / PPL 8.79**
  * **2nd:** `q+k+v+o` ($r=2$, 147.5K params) → **Val Loss 2.1857 / PPL 8.90**
  * **3rd:** `q+v` ($r=4$, 147.5K params) → **Val Loss 2.2011 / PPL 9.04**
  * Single matrices (`v`: 9.18, `o`: 9.22, `q`: 9.74, `k`: 9.77 PPL) underperform multi-module adaptation.
* **E2E NLG (`gpt2-medium`, 393K budget):**
  * `q+k` ($r=4$) achieves **65.06 BLEU** (PPL 3.90), `k` ($r=8$) **64.90 BLEU** (PPL 4.05), `v` ($r=8$) **64.34 BLEU** (PPL 3.77), `q` ($r=8$) **63.72 BLEU** (PPL 4.09), `o` ($r=8$) **63.49 BLEU** (PPL 3.69), and `q+v` ($r=4$) **63.37 BLEU** (lowest PPL **3.59**).

### 3. SVD & Pretrained $W_0$ Amplification (Middle Layer, $r=8$ vs. $r=64$)

| Task & Layer | Rank $r$ | $W_q$ Amplification ($\|\Delta W\|_F / \|U^\top W_0 V\|_F$) | $W_v$ Amplification ($\|\Delta W\|_F / \|U^\top W_0 V\|_F$) |
| :--- | :---: | :---: | :---: |
| **E2E NLG** (`gpt2-medium`, Layer 12) | 8 | **6.33×** | **6.19×** |
| **E2E NLG** (`gpt2-medium`, Layer 12) | 64 | 0.73× | 0.79× |
| **Stanford Alpaca** (`gpt2`, Layer 6) | 8 | **1.47×** | **1.72×** |
| **Stanford Alpaca** (`gpt2`, Layer 6) | 64 | 0.16× | 0.18× |

- Consistent with Hu et al. (2021) Section 7.3, lower-rank adapters ($r=8$) strongly amplify task-relevant directions that are not dominant in $W_0$ — with markedly stronger amplification on the narrow structured task (**E2E NLG**: ~6.2×) than on broad multi-task instruction tuning (**Alpaca**: ~1.5–1.7×).

---

## How to Run

### Google Colab (Recommended)
1. Open any notebook in Google Colab and select a GPU runtime (**Runtime → Change runtime type → T4 / L4 GPU**).
2. Run all cells — dependencies are pre-installed (or installed in Cell 0 via `pip install -q datasets nltk` for `LLM(GPTE2E).ipynb`), and all datasets are fetched automatically from Hugging Face / GitHub.

### Local Environment
```bash
pip install torch transformers datasets nltk numpy pandas matplotlib scikit-learn pyarrow
jupyter notebook
```

---

## References

- **LoRA:** Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- **GLUE / MNLI:** Williams, A., Nangia, N., & Bowman, S. (2018). *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference*.
- **BANKING77:** Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders*.
- **LEDGAR / LexGLUE:** Tuggener, D., et al. (2020) & Chalkidis, I., et al. (2022). *LexGLUE: A Benchmark Dataset for Legal Language Understanding in English*.
- **E2E NLG:** Novikova, J., Dušek, O., & Rieser, V. (2017). *The E2E Dataset: New Challenges for End-to-End Generation*.
- **WikiSQL:** Zhong, V., Xiong, C., & Socher, R. (2017). *Seq2SQL: Generating Structured Queries from Natural Language using Reinforcement Learning*.
- **Stanford Alpaca:** Taori, R., et al. (2023). *Stanford Alpaca: An Instruction-following LLaMA Model*.
