# Protocol of the final run

This is the protocol text from the header of the notebook, unchanged. It was written after a pilot run on a
different split and before the final run (run tag `7b3fd7c3-75348ee6`), which was executed once.

## Research questions and pre-specified hypotheses
Setting: a self-supervised vision foundation model (DINOv2 ViT-S/14) is adapted to 5-grade DR grading on a
class-imbalanced training set (APTOS 2019) and evaluated in-domain (held-out APTOS) and on an external dataset
(IDRiD, never used for training, model selection or tuning).

- **H1 (blind spot).** With standard cross-entropy, adapted models detect severe DR (grades 3-4) much less
  often than overall accuracy suggests, and this persists on the external dataset.
- **H2 (remedies and adaptation mode).** Imbalance remedies raise severe-case sensitivity, and the size of the
  gain depends on the adaptation mode (linear probe, LoRA, full fine-tuning); tested as a difference in gains.
- **H3 (free remedy).** Post-hoc logit adjustment (tau = 1, no retraining) reaches severe-case sensitivity
  comparable to training-time remedies.
- **H4 (ranking vs threshold).** Gains in sensitivity come with a loss of specificity; if AUC is unchanged the
  remedy moves the operating point instead of improving the model.
- **H5 (transfer of tuning).** A tau tuned on in-domain validation data does not transfer to a dataset with a
  different class prevalence (IDRiD has about 30% severe cases against about 13% in APTOS training data).

## Design
- **Adaptation (3):** linear probe on frozen features, LoRA (rank 8 on the attention qkv projections), full fine-tuning.
- **Remedies (4 training-time + 2 post-hoc):** cross-entropy (`ce`), class-weighted CE (`weighted`), focal loss
  (`focal`), balanced softmax (`balanced_softmax`); post-hoc logit adjustment on the `ce` models with tau = 1
  (`ce+posthoc(tau=1)`) and with tau tuned on APTOS validation macro-F1 (`ce+posthoc(val-tuned)`).
- **All 12 training combinations are fully crossed**, 3 seeds each; hyper-parameters are identical across remedies
  (no per-remedy tuning); the checkpoint with the best validation macro-F1 is kept in every run.
- **Split:** near-duplicate APTOS images (cosine similarity of frozen features > 0.99) are grouped and never
  separated across train/validation/test (stratified group split, about 70/10/20).
- **Primary endpoints:** severe-case sensitivity and specificity (grades 3-4 versus 0-2, default argmax rule) and
  AUC for severe versus not severe; **secondary:** macro-F1, quadratic weighted kappa, referable-DR (grades >= 2)
  sensitivity/specificity/AUC, lowest per-grade recall, ECE. PPV is deliberately not a headline metric because it
  depends on class prevalence, which differs between the two datasets.
- **Statistics:** 95% confidence intervals by bootstrap over test images (2,000 resamples, the same resamples for
  every method so comparisons are paired); differences to `ce` and differences of differences between adaptation
  modes use the same resamples. Seed standard deviations are reported separately. Comparisons are exploratory and
  unadjusted for multiplicity.

## Limitations to state in the paper
One backbone (ViT-S/14 DINOv2), 224-pixel inputs (fine lesions are partly lost), one external dataset
(IDRiD; both datasets come from India), three seeds, no hyper-parameter tuning, prevalence shift between datasets,
and the protocol was refined after a pilot run on a different split (the pilot results are not reused).
