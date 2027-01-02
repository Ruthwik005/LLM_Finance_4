# pretrained/

Place downloaded pretrained model directories here (one sub-folder per model). **No pretrained weights ship with this repo and none are
claimed to exist.** The smoke pipeline only produces a clearly labelled `smoke` model trained on SYNTHETIC data (no market value).

## Use a pretrained model as-is (mode 1)
1. Put the exported directory (the one containing `model_card.json`, `serving_config.json`, `lgbm_H*.txt`, `calib.json`, `encoder.pt`, `policy.pt`)
   into `artifacts/models/<name>/` at the repo root. The app's Model Centre scans `artifacts/models/*/model_card.json`; activate it there.
   Check it first: `python -m ai_models.serving.selfcheck --model-dir artifacts/models/<name> --synthetic-state`.
2. Or keep it here and copy: `cp -r ai_models/pretrained/<name> artifacts/models/<name>`.

## Continue training on top of a pretrained policy (mode 2, fine-tune)
```bash
python -m ai_models.train.train_policy --config btc_bybit_default.yaml bybit_3day.yaml --mode finetune --init-from ai_models/pretrained/<name> \
    --steps 50000 --lr-scale 0.3 [--freeze-fusion] --out-name policy_ft
```
`--init-from` accepts a directory containing `policy.pt` or the file. The architecture must match (algo, embed_dim, policy.use_signals,
policy.use_news, hidden sizes); a mismatch prints exactly which fields differ. Your encoder and LightGBM models must be the ones the policy was
trained with (the exported directory contains them), otherwise embeddings and signals have a different meaning.
To adapt the encoder too: `python -m ai_models.train.train_encoder --init-from <encoder.pt> --lr-scale 0.3` (recomputes embeddings),
then fine-tune the policy.

## Validate a pretrained policy on your data without training
`python -m ai_models.train.train_policy --config btc_bybit_default.yaml bybit_3day.yaml --mode pretrained --init-from ai_models/pretrained/<name> --out-name policy_pretrained`
then `python -m ai_models.evaluate.run_ladder --policies pre=policy_pretrained`.

## Publish yours
```bash
python -m ai_models.export.export_to_app --config btc_bybit_default.yaml bybit_3day.yaml --policy policy_E5 --encoder enc_tcn_mha --name quoteo-btc-v1 --kind research --zip
```
produces `artifacts/models/quoteo-btc-v1/` and `quoteo-btc-v1.zip` (host it on a GitHub release, a Hugging Face model repo or Drive). Include the
config YAML used, `data_audit.json`, the evaluation report, licences (FinBERT weights are CC BY-NC-SA 4.0; Bybit data terms (unlicensed: treat the data as private, read Bybit's terms)) and the card's
metrics. Never publish numbers you did not measure: the exporter copies metrics only from reports that exist.

## What is pretrained here
Nothing ships. The only third-party pretrained weights the pipeline uses are FinBERT (`ProsusAI/finbert`, frozen, downloaded from Hugging Face on first use); LightGBM, the encoder and the SAC/TD3 policies are trained from scratch. A model trained on a different feature set (not the current F = 45 schema hash) will be refused or flagged by the serving package.
