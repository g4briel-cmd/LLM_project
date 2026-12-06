# LLM Project — Empirical Study of LoRA (Low-Rank Adaptation)

A from-scratch PyTorch implementation and experimental study of **LoRA: Low-Rank Adaptation of Large Language Models** (*Hu et al., 2021*), evaluating how low-rank adaptation behaves across **in-paper baselines** and **more complex out-of-paper tasks** for both encoder and decoder Transformer architectures.

---

## Project Overview

LoRA freezes the pretrained weight matrices $W_0 \in \mathbb{R}^{d \times k}$ and injects trainable low-rank decomposition matrices $A \in \mathbb{R}^{r \times k}$ and $B \in \mathbb{R}^{d \times r}$ with $r \ll \min(d, k)$:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x$$

At inference time, the adapter can be merged directly into the base weights ($W = W_0 + \frac{\alpha}{r} B A$), introducing **zero additional inference latency**.

### Research Questions

Across each model and dataset pair, we investigate three main axes:

1. **Rank Effect Analysis:** How does validation performance and peak GPU memory scale across ranks $r \in \{1, 2, 4, 8, 16, 32\}$ compared to Full Fine-Tuning? Does the low-rank hypothesis still hold on higher-complexity tasks?
2. **Which Weights to Adapt:** Under a matched LoRA parameter budget ($\sim 300\text{K}$ parameters), how does adapting attention projections ($\{W_q, W_v\}$ or $\{W_q, W_k, W_v, W_o\}$) compare against MLP layers ($\{W_{\text{in}}, W_{\text{out}}\}$) or all linear layers?
3. **Singular Vector & Subspace Analysis (Paper Sections 7.2 & 7.3):**
   - Normalized Grassmann subspace similarity $\phi(A_1, A_2, i, j) = \frac{\|U_{A_1}^{i\top} U_{A_2}^j\|_F^2}{\min(i, j)}$ across **ranks**, **random seeds**, and **datasets**.
   - Singular value spectrum decay and **effective rank** across Transformer layers.
   - Alignment and **amplification factor** of $\Delta W$ relative to the pretrained weight matrix $W_0$.

### Overall Experimental Design

The broader project compares **two model families** (an encoder and a decoder), each evaluated on an **in-paper baseline** plus **more complex out-of-paper datasets**:

| Track | Backbone | In-Paper Baseline | Complex Out-of-Paper Stress Tests |
| :--- | :--- | :--- | :--- |
| **Encoder** | `roberta-base` | `GLUE-MNLI` (3-class NLI) | `BANKING77` (77-class intent classification), `LEDGAR` (100-class legal clauses) |
| **Decoder** | `GPT-2` | Data-to-Text NLG (BLEU baseline) | `WikiSQL` (Text-to-SQL), `Alpaca` (Instruction following) |

---

## Repository Contents

| File | Description |
| :--- | :--- |
| [`roberta_mnli_banking77_lora.ipynb`](./roberta_mnli_banking77_lora.ipynb) | Complete from-scratch PyTorch LoRA implementation and experiments on `roberta-base` for **GLUE-MNLI** and **BANKING77** (Rank Sweep, Attention vs. MLP, SVD/Subspace Analysis, Weight-Merging Latency Check, and Qualitative Inferences). |

---

## Key Findings (`roberta-base`: GLUE-MNLI vs. BANKING77)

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

### 2. Which Weights to Adapt (Matched $\sim 300\text{K}$ Budget)

| Adapted Modules | Rank | LoRA Params | MNLI Val Acc | BANKING77 Val Acc |
| :--- | :---: | :---: | :---: | :---: |
| `Attn {Wq, Wv}` | 8 | 294.9K | **79.85%** | 90.78% |
| `All-Attn {Wq, Wk, Wv, Wo}` | 4 | 294.9K | 79.80% | 90.91% |
| `MLP-Only {Win, Wout}` | 3 | 276.5K | 78.95% | **91.36%** |
| `Attn + MLP (All Linear)` | 2 | 331.8K | 79.25% | 90.91% |

- Attention adaptation leads slightly on **MNLI**, whereas **MLP-only adaptation** achieves the highest accuracy on **BANKING77** (**91.36%**), showing that the optimal target modules depend on task structure.

### 3. Singular Vector & Subspace Analysis

- **Low effective rank:** Even when trained at $r=32$, the spectral-entropy effective rank of $\Delta W$ collapses to **~2.7 on $W_q$** and **~4.0–4.3 on $W_v$** for both datasets.
- **Task-specific subspaces:** Cross-rank and cross-seed subspace overlaps are well above the random baseline ($8/768 \approx 0.010$), whereas cross-dataset overlap between MNLI and BANKING77 is near-orthogonal ($\phi(8,8) = 0.043$ on $W_q$, $0.026$ on $W_v$).
- **Amplification of pretrained directions:** Learned $\Delta W$ aligns more strongly with $W_0$ than random subspaces, with amplification factors of **~6.0–6.5×** at $r=4$ and **~4.0–4.2×** at $r=8$.

### 4. Weight Merging & Inference Latency

- Merging $W = W_0 + \frac{\alpha}{r} B A$ matches unmerged logits within a max absolute difference of **$4.65 \times 10^{-6}$**.
- Single-sample (`batch_size=1`) latency drops from **17.78 ms** (unmerged) to **10.02 ms** (merged), eliminating **+77.4%** dynamic branch overhead.

---

## How to Run

### Google Colab (Recommended)
1. Open [`roberta_mnli_banking77_lora.ipynb`](./roberta_mnli_banking77_lora.ipynb) in Google Colab.
2. Select a GPU runtime (**Runtime → Change runtime type → T4 / L4 GPU**).
3. Run all cells — all dependencies (`torch`, `transformers`, `pandas`, `numpy`, `matplotlib`, `scikit-learn`) are pre-installed in Colab, and datasets are fetched directly via Hugging Face Parquet endpoints.

### Local Environment
```bash
pip install torch transformers numpy pandas matplotlib scikit-learn pyarrow
jupyter notebook roberta_mnli_banking77_lora.ipynb
```

---

## References

- **LoRA:** Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- **GLUE / MNLI:** Williams, A., Nangia, N., & Bowman, S. (2018). *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference*.
- **BANKING77:** Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders*.
