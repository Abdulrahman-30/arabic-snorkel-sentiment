# Data

This folder contains `Arabic.csv`, the input dataset used by the weak supervision pipeline.

Expected columns:

| Column | Description |
|---|---|
| `text` | Arabic tweet/text content |
| `Sentiment` | Binary sentiment label: `0` negative, `1` positive |

The pipeline creates train/test/weak-supervision splits inside `outputs/`.
