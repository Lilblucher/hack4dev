"""
predict.py  -  apply a saved model to a parquet file of pixels (e.g. the organisers' hidden test set).

Usage (Terminal or %run, inside Building_Age_Classification):

    # Madrid test pixels, with the Madrid (Stage 1) model:
    python predict.py --model runs/lightgbm/models/stage1.joblib --test madrid_test.parquet \
                      --context data/madrid_train.parquet --out predictions_madrid.csv

    # Amsterdam test pixels, with an adapted model made by transfer.py:
    python predict.py --model runs/lightgbm/models/amsterdam_n25_seed42.joblib --test amsterdam_test.parquet \
                      --context data/amsterdam_data.parquet --out predictions_amsterdam.csv

--test     parquet file in the same format as the provided data (labels not required)
--context  the provided data of the same city. Recommended: the neighbourhood features are then
           computed with all known pixels around each test pixel, exactly as during training.
--out      CSV with px_key, py_key, predicted_class (1-4)

If the test file contains weighted_mean_year, the macro F1 is printed as well.
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))   # find bac.py next to this script
import bac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="e.g. runs/lightgbm/models/stage1.joblib or runs/lightgbm/models/amsterdam_n25_seed42.joblib")
    ap.add_argument("--test", required=True)
    ap.add_argument("--context", default=None)
    ap.add_argument("--out", default="predictions.csv")
    a = ap.parse_args()

    m = joblib.load(a.model)
    clean = (m.extra_clean if isinstance(m, bac.Stage1) else m.stage1.extra_clean)
    dt = bac.load_city(a.test, clean)
    dc = bac.load_city(a.context, clean) if a.context else None
    if dc is not None:
        # never let a test pixel also appear in the context
        test_keys = set(zip(dt["px"].tolist(), dt["py"].tolist()))
        keep = np.array([(x, y) not in test_keys for x, y in zip(dc["px"].tolist(), dc["py"].tolist())])
        dc = {k: (v[keep] if k in ("cube", "px", "py", "y", "wmy", "coverage") else v) for k, v in dc.items()}

    pred = m.predict(dt, context=dc)
    pd.DataFrame({"px_key": dt["px"], "py_key": dt["py"], "predicted_class": pred}).to_csv(a.out, index=False)
    print(f"Predicted {len(pred):,} pixels -> {a.out}")
    print("Predicted class counts:", {int(c): int((pred == c).sum()) for c in bac.CLASSES})
    if (dt["y"] > 0).all():
        print(f"Macro F1 against the labels in the test file: {f1_score(dt['y'], pred, average='macro'):.4f}")


if __name__ == "__main__":
    main()
