# Model submission code

The code uses the preprocessing helpers in `preprocessing.py` and
`feature_eng.py`. The final serving model is XGBoost.

## Estimation

Run from this directory, supplying the raw training and OOT1 CSV paths:

```bash
python estimation.py --train_csv <train.csv> --oot1_csv <oot1.csv> \
  --raw_imputer_csv <raw_data_imputer.csv>
```

All three arguments are optional; they default to the corresponding files in
`Project/Data/`. `estimation.py` recreates the engineered features, fits the feature imputer using
`utils.median_table_by_ateco_sector`, and trains XGBoost. It writes
`Data/feature_imputer.csv` and `Artifacts/xgb_model.pkl`. OOT1 is used for
early stopping and evaluation; OOT2 is not used.

This short script trains the selected XGBoost serving model. The other
candidate models and their comparisons are in the project notebooks.

## Prediction

`prediction.py` provides `predict(df)`, which accepts a pandas DataFrame of raw
input rows and returns one raw probability per row. It uses the saved imputers
and `Artifacts/xgb_model.pkl`; it does not retrain the model.

## Harness

Your current `harness.py` performs the inference steps directly using the same
preprocessing helpers. Run it from this directory with:

```bash
python harness.py --input_csv <input.csv> --output_csv <predictions.csv>
```

The current harness output contains one prediction column, in input row order.
It expects `Data/raw_data_imputer.csv`, `Data/feature_imputer.csv`, and
`Artifacts/xgb_model.pkl` to exist. Run estimation first if the model or
feature imputer needs to be regenerated.
