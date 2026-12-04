# Paper summary: An Image is Worth 16x16 Words (ViT)

**Dosovitskiy et al., ICLR 2021** — https://arxiv.org/abs/2010.11929

## Problem

In NLP, Transformers became the standard architecture, but in computer vision CNNs still dominated.
Earlier attempts to use attention in vision either combined it with convolutions or used special
attention patterns that were hard to scale. **Question:** can a *pure* Transformer, with almost no
image-specific design, classify images as well as the best CNNs?

## Key idea

Treat an image like a sentence of words:

1. **Patch embedding:** split the image into fixed-size patches (16×16 for 224×224 images),
   flatten each patch and map it with one linear layer to a vector (a "token").
2. **[CLS] token + position embeddings:** add one extra learnable token whose final output is used
   for classification, and add learnable 1D position embeddings so the model knows where each
   patch came from.
3. **Standard Transformer encoder:** blocks of multi-head self-attention + MLP, with LayerNorm
   before each part and residual connections around each part. Every patch can attend to every
   other patch from the first layer.
4. **Pre-train big, then fine-tune:** pre-train on a large dataset, then fine-tune on the target task.

**Inductive bias:** a CNN builds in locality and translation equivariance in every layer. ViT has
much less of this (only the patch split and position embeddings), so it must **learn** spatial
structure from data. Result: ViT is worse than ResNets on mid-size data, but **large-scale
pre-training beats the inductive bias**.

## Model variants (Table 1)

| Model     | Layers | Hidden size | MLP size | Heads | Params |
|-----------|--------|-------------|----------|-------|--------|
| ViT-Base  | 12     | 768         | 3072     | 12    | 86M    |
| ViT-Large | 24     | 1024        | 4096     | 16    | 307M   |
| ViT-Huge  | 32     | 1280        | 5120     | 16    | 632M   |

"ViT-L/16" = ViT-Large with 16×16 patches.

## Main table (Table 2, top-1 accuracy %, after fine-tuning)

| Dataset          | ViT-H/14 (JFT) | ViT-L/16 (JFT) | ViT-L/16 (I21k) | BiT-L ResNet152x4 | Noisy Student EffNet-L2 |
|------------------|----------------|----------------|-----------------|-------------------|-------------------------|
| ImageNet         | **88.55**      | 87.76          | 85.30           | 87.54             | 88.4 / 88.5             |
| CIFAR-10         | **99.50**      | 99.42          | 99.15           | 99.37             | —                       |
| CIFAR-100        | **94.55**      | 93.90          | 93.25           | 93.51             | —                       |
| VTAB (19 tasks)  | **77.63**      | 76.28          | 72.72           | 76.29             | —                       |
| TPUv3-core-days  | 2.5k           | 0.68k          | 0.23k           | 9.9k              | 12.3k                   |

ViT pre-trained on JFT-300M (300M images) matches or beats the best CNNs while needing
**much less pre-training compute** (2.5k vs 9.9k–12.3k TPU-core-days).

**Data size matters (Fig. 3, 4):** pre-trained only on ImageNet (1.3M images), large ViTs are
**worse** than ResNets (BiT); with ImageNet-21k (14M) they are comparable; only with JFT-300M do
they clearly win. On smaller JFT subsets, ViT overfits more than ResNets.

## Limitations

- **Needs huge pre-training data:** without it (ImageNet-size or smaller), ViT underperforms CNNs
  of similar size, and JFT-300M is a private dataset.
- **Only classification:** detection and segmentation were left for future work.
- **Cost of attention grows with the square of the number of patches**, which limits small patch
  sizes and high resolutions.
- **Self-supervised pre-training** was only briefly explored and still lagged far behind
  supervised pre-training.

## Connection to my experiment (Stage 2)

My setting is the paper's **weak zone**: a small ViT (~0.82M params) trained **from scratch** on
CIFAR-100 (50k images, **no pre-training**). The paper predicts that ResNet should win there, and
it did: ResNet-56 68.67% vs ViT 55.09% test accuracy (see `ANALYSIS.md`). The paper's 94.55% on
CIFAR-100 needs pre-training on 300M images; my result shows what happens without it.