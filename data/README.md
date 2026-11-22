# data/

Local data only. Everything in this folder except this README is ignored by git.

Suggested layout:

```
data/
  raw/          photos downloaded from Kobo (by submission _id)
  labels/       label exports (CSV)
  embeddings/   computed embeddings (parquet), one file per model
  splits/       train / calibration / test split definitions (by event or region)
```

To work on a second laptop, sync this folder separately (OneDrive/SharePoint or Azure Blob), not via git.
