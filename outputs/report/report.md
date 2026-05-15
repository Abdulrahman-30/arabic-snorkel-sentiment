# Arabic Weak Supervision Experiment Report
## Experiment Summary
- Seed: 42
- Threshold: 0.55
- Unlabeled pool: 3401
- Small gold: 200
- Test set: 851
- LF coverage: 0.1949
- Weak train size after balancing: 482

## Best Model
- Best by Macro-F1: **combined_weak_plus_gold**
- Accuracy: **0.692**
- Macro-F1: **0.681**
- AUC: **0.748**

## Model Metrics

| model                   |   train_size |   accuracy |   precision_macro |   recall_macro |   f1_macro |   precision_weighted |   recall_weighted |   f1_weighted |      auc |
|:------------------------|-------------:|-----------:|------------------:|---------------:|-----------:|---------------------:|------------------:|--------------:|---------:|
| combined_weak_plus_gold |          682 |   0.692127 |          0.685042 |       0.678987 |   0.680698 |             0.689537 |          0.692127 |      0.689571 | 0.748242 |
| weak_supervision        |          482 |   0.655699 |          0.649963 |       0.651812 |   0.650479 |             0.658602 |          0.655699 |      0.656753 | 0.692688 |
| baseline_gold           |          200 |   0.640423 |          0.647317 |       0.600034 |   0.585816 |             0.645569 |          0.640423 |      0.607906 | 0.722615 |
