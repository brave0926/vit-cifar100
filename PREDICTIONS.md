# Predictions (written before the official runs)

## Setup: what "same budget" means here

**Same for both models**
- Dataset: CIFAR-100 (50,000 train / 10,000 test, 100 classes, 500 images per class)
- Input resolution: 32×32
- Augmentation: random crop (padding 4) + horizontal flip
- Epochs: 164, batch size: 128 (390 steps per epoch, ~64k steps in total)
- Seed: 0 (one run per model), mixed precision (AMP, bf16), one RTX 4090
- Model size: ResNet-56 **858,868** params vs ViT **822,756** params (~4% difference)

**Different (each model's own standard recipe)**

| | ResNet-56 | ViT |
|---|---|---|
| Architecture | CNN, 56 layers, shortcuts (Stage 1 code) | patch 4×4 → 64 tokens + [CLS], dim 128, 6 blocks, 4 heads, MLP 256 |
| Optimizer | SGD, lr 0.1, momentum 0.9, wd 1e-4 | AdamW, lr 1e-3, wd 0.05 |
| LR schedule | ÷10 at epochs 82 and 123 | 5 warmup epochs + cosine decay |

**Why the optimizers differ:** each model uses the recipe it was designed with.
ViT trained with plain SGD and step drops trains poorly, so using the ResNet recipe
for both would make the comparison unfair to ViT. The changed setting is the
**architecture**: CNN vs Transformer.

**Rule:** with one seed, a gap of ≤ 1%p counts as "no difference".

---

## Q1. Which model will have the lower final TEST error, and by how much?

**Prediction:** ResNet-56 clearly wins. Test error around **30%** for ResNet-56 vs
around **45–50%** for ViT, so a gap of **more than 10%p**.

**Why:** the paper (§3.1, §4.2, Fig. 3) shows that ViT loses to ResNets when trained
only on small or mid-size data, and wins only after pre-training on very large
datasets (JFT-300M). A CNN has built-in inductive biases (locality, translation
equivariance), so it learns useful image features from little data. ViT must learn
these from data, and CIFAR-100 gives only 500 images per class, with no pre-training.

## Q2. Which model will have the lower final TRAIN error?

**Prediction:** both models will reach a **low** training error (below ~15%).
I don't expect a clear winner on training error (it may be within a few %p).

**Why:** both models have ~0.85M parameters and train for 164 epochs, which is enough
to fit most of the 50,000 training images. Unlike plain-56 in Stage 1, neither model
should have an optimization problem: ResNet-56 has shortcuts, and ViT also has
residual connections (`x + attn(...)`, `x + mlp(...)`) plus LayerNorm and warmup.

## Q3. Will ViT overfit (big gap between train and test error)?

**Prediction:** **yes.** ViT's train–test gap will be much larger than ResNet-56's.

**Why:** ViT can fit the training images, but without locality built in it does not
generalise well from few examples per class. The failure is in **generalisation**,
not optimisation, which is the opposite of Stage 1, where plain-56 failed to train.

## Q4. Which model learns faster in the first ~20 epochs?

**Prediction:** **ResNet-56** reaches a lower test error earlier.

**Why:** convolutions start with a useful assumption (nearby pixels belong together),
so useful features appear quickly. ViT first has to learn which patches are related,
and starts with 5 warmup epochs at a small learning rate.

---

## Summary

| Question | Prediction |
|---|---|
| Q1. Final test error | ResNet-56 ≈ 30% < ViT ≈ 45–50% (gap > 10%p) |
| Q2. Final train error | both low (< ~15%), no clear winner |
| Q3. Overfitting | ViT has a much larger train–test gap |
| Q4. Early learning | ResNet-56 faster |
