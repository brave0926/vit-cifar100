# Analysis: my prediction vs the result

**Setup:** CIFAR-100, 164 epochs, batch 128, one seed (0), AMP, one RTX 4090.
Same data, augmentation, epochs, batch size and resolution for both models; model size matched
(ResNet-56 858,868 params vs ViT 822,756 params). Each model uses its own standard optimizer recipe
(ResNet-56: SGD + step schedule; ViT: AdamW + warmup + cosine).

**Rule from the task:** with only one run, a gap of about **1%p or less** counts as **no difference**.

---

## Results (final epoch, from `results/results.md`)

| Model     | Params  | Optimizer | Train error (%) | Test error (%) | Test acc (%) | Time (min) |
|-----------|---------|-----------|-----------------|----------------|--------------|------------|
| ResNet-56 | 858,868 | SGD       | 1.89            | **31.33**      | 68.67        | 15.3       |
| ViT       | 822,756 | AdamW     | 0.05            | **44.91**      | 55.09        | 10.0       |

Best test error during training: ResNet-56 30.21% (epoch 86), ViT 44.89% (epoch 158).
Training curves: `results/curves.png`

Test error at selected epochs (from `log.csv`):

| Epoch | ResNet-56 | ViT   | Gap (ViT − ResNet) |
|-------|-----------|-------|--------------------|
| 1     | 92.96     | 88.76 | −4.20              |
| 5     | 69.32     | 69.92 | +0.60              |
| 10    | 57.25     | 58.59 | +1.34              |
| 15    | 52.21     | 52.24 | +0.03              |
| 20    | 47.20     | 49.98 | +2.78              |
| 30    | 46.40     | 47.49 | +1.09              |
| 82    | 40.14     | 47.81 | +7.67              |
| 83    | 30.62     | 46.83 | +16.21             |
| 164   | 31.33     | 44.91 | +13.58             |

---

## Q1. Which model has the lower final TEST error?

- **Predicted:** ResNet-56 clearly wins (~30% vs ~45–50%), gap > 10%p.
- **Result:** ResNet-56 31.33% vs ViT 44.91% → ResNet better by **13.58%p**.
- **Match:** **Yes.**
- **Why:** this matches the paper's main finding (§4.2, Fig. 3): without large-scale pre-training,
  ViT is worse than a CNN of similar size. A CNN has built-in inductive biases (locality and
  translation equivariance from small shared filters), so it learns useful features from only
  500 images per class. ViT has almost no such bias: attention connects every patch to every patch,
  and even the patch positions must be learned (`pos_embed`). It has to learn these regularities
  from the data, and CIFAR-100 does not provide enough data for that.

## Q2. Which model has the lower final TRAIN error?

- **Predicted:** both low (< ~15%), no clear winner.
- **Result:** ResNet-56 1.89%, ViT **0.05%** → both low, but ViT lower by 1.84%p.
- **Match:** **Partly.** Both are low as predicted, but ViT is lower by more than 1%p.
- **Why:** ViT fits the training data faster and more completely. At epoch 82, ViT's training error
  was already 5.39%, vs 24.11% for ResNet-56. Attention can relate any patch to any other patch, so
  the model is very flexible and can memorise individual training images. Neither model has an
  optimization problem (unlike plain-56 in Stage 1): both have residual connections.

## Q3. Does ViT overfit (big gap between train and test error)?

- **Predicted:** yes, a much larger train–test gap than ResNet-56.
- **Result:** train–test gap: ViT **44.86%p** (0.05 → 44.91) vs ResNet-56 **29.44%p** (1.89 → 31.33).
- **Match:** **Yes.**
- **Evidence:**
  - From about epoch 25, ViT's training error falls from ~35% to ~0%, while its test error improves
    only from ~48% to ~45%. The extra training is mostly memorisation.
  - In the last ~40 epochs, ViT's test **loss** rises (2.955 at epoch 128 → 3.004 at epoch 164)
    while its test error stays almost flat: the model becomes more confident on the images it still
    gets wrong.
- **Why:** this is a **generalisation** problem, not an optimisation problem, which is the opposite
  of Stage 1. There, plain-56 could not even fit the training set (high train error). Here, ViT fits
  the training set almost perfectly but does not transfer that to new images, because nothing in
  its architecture tells it that nearby pixels belong together.

## Q4. Which model learns faster in the first ~20 epochs?

- **Predicted:** ResNet-56 reaches a lower test error earlier.
- **Result:** in the first 15 epochs the two curves are almost identical (gaps 0.6, 1.3, 0.03%p),
  and ViT is even ahead at epoch 1 (88.76% vs 92.96%). ResNet-56 pulls ahead only from about
  epoch 20 (+2.78%p).
- **Match:** **No.** Early learning speed is about the same.
- **Why:** in the first epochs both models learn coarse, easy cues (colour, overall shape), which
  both architectures can capture. The difference appears later, when finer features matter: ResNet
  keeps improving on the test set, while ViT increasingly fits the training set instead.
  At epoch 1, ViT's advantage is probably a schedule effect: ResNet starts at a large lr (0.1),
  ViT at a small warmup lr (0.0002).

---

## Summary

| Question | Prediction | Result | Match |
|---|---|---|---|
| Q1. Final test error | ResNet wins by > 10%p | ResNet wins by 13.58%p | ✅ Yes |
| Q2. Final train error | both low, no clear winner | both low, ViT lower by 1.84%p | ⚠️ Partly |
| Q3. ViT overfits | yes | gap 44.86%p vs 29.44%p | ✅ Yes |
| Q4. Early learning | ResNet faster | about equal until ~epoch 15 | ❌ No |

**Main conclusion:** on a small dataset trained from scratch, a CNN beats a ViT of the same size
and training budget by a large margin. ViT can fit the training data even better, but it
generalises much worse. This supports the paper's claim that ViT's lack of inductive bias must be
compensated by large-scale data.

---

## Limitations

- **One seed per model:** gaps close to 1%p (Q2: 1.84%p; Q4 epochs 10 and 30) are not strongly
  reliable. The main result (13.58%p) is far above that threshold.
- **Different optimizers and schedules:** each model uses its standard recipe, so the comparison is
  "architecture + its usual recipe". Part of the final gap comes from ResNet's lr drop at epoch 83
  (40.14% → 30.62%). However, ResNet-56 was already 7.67%p better just before the drop.
- **Simple augmentation only** (crop + flip, the same for both models). Typical ViT training on small
  data uses much stronger regularisation (e.g. RandAugment, Mixup/CutMix, label smoothing, dropout),
  which would likely reduce ViT's overfitting. These were not used, to keep the budget identical.
- **Small ViT** (dim 128, 6 blocks, patch 4×4) to match ResNet-56's size; much smaller than the
  paper's ViT-Base (86M params). No pre-training, unlike the paper's best results.
- **Final epoch reported, not best:** ResNet-56's best test error was 30.21% (epoch 86), 1.12%p
  better than its final value; ViT's best (44.89%) equals its final value.