'''
Title: train.py
Function: crossvalidation, training, and comparing results when choosing the correction factor to minimize rmspe
'''

import time
import numpy as np
import pandas as pd

from tensorflow import keras
from sklearn.preprocessing import StandardScaler

from dataPrep import * 
from models import *

LEARNING_RATE = 0.001
PATIENCE = 5
MAX_EPOCHS = 25
BATCH_SIZE = 1024
SEED = 42

FOLDS = [(pd.Timestamp("2015-06-13"), pd.Timestamp("2015-07-31")),
         (pd.Timestamp("2015-04-26"), pd.Timestamp("2015-06-13"))]
#just 2 folds because 1 we dont have that much data 2 ran out of time

MODELS = {"cnn": build_cnn, "lstm": build_lstm,
          "cnn_lstm": build_cnn_lstm, "cnn_lstm_parallel": build_cnn_lstm_parallel}

def prep_fold(train, cutoff, val_end): 
    timelines, store_to_row, start_date = build_timelines(train, cutoff)
    trading = (train["Open"] ==1) & (train["Sales"] >0)
    train_rows = train[trading & (train["Date"] <= cutoff)]
    val_rows = train[trading & (train["Date"] > cutoff) & (train["Date"] <=val_end)]

    tr = build_arrays(train_rows, timelines, store_to_row, start_date, cutoff, training=True)
    va = build_arrays(val_rows, timelines, store_to_row, start_date, cutoff, training=False)
    sc = StandardScaler()
    tr[2][:, [2,3]] = sc.fit_transform(tr[2][:,[2,3]]) #Xn
    #   TR[2] is x_cont, just rescaling continuous feats (compdist and compmonthsopen [Not actual names!!!!!])
    va[2][:,[2,3]] = sc.transform(va[2][:,[2,3]])
    #    same but for the other subset
    return tr, va, train_rows, val_rows

def baseline_rmspe(train_rows, val_rows): 
    llaves = ["StoreID", "DayOfWeek", "Promo"]
    medians = train_rows.groupby(llaves)["Sales"].median().reset_index(name="PredSales")
    val_pred = val_rows.merge(medians, on=llaves, how="left")
    return rmspe(val_pred["Sales"], val_pred["PredSales"])#benchmark: predicting median sales for all stores

def best_correction(y_true_log, pred_log): #Read that rmspe overpenalizes overpredictions vs underpredictions
    true = np.expm1(y_true_log)
    pred = np.expm1(pred_log)
    factors = np.arange(0.95, 1.051, 0.005) # 0.950, 0.955, ..., 1.050
    scores = [rmspe(true, pred * f) for f in factors]
    best = int(np.argmin(scores)) #choose the one that minimized rmspe
    return float(factors[best]), float(scores[best])

def train_and_eval(build_fn, tr, va, cat_sizes):
    keras.utils.set_random_seed(SEED)
    Xs_tr, Xc_tr, Xn_tr, y_tr = tr
    Xs_va, Xc_va, Xn_va, y_va = va
    model = build_fn(cat_sizes, n_cont=Xn_tr.shape[1], output_bias=float(y_tr.mean()))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE, clipnorm=1.0),
                  loss="mse")
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                          restore_best_weights=True)

    start = time.time()
    history = model.fit(make_inputs(Xs_tr, Xc_tr, Xn_tr), y_tr,
                        validation_data=(make_inputs(Xs_va, Xc_va, Xn_va), y_va),
                        epochs=MAX_EPOCHS, batch_size=BATCH_SIZE, callbacks=[early])
    minutes = (time.time() - start) / 60

    pred_log = model.predict(make_inputs(Xs_va, Xc_va, Xn_va), batch_size=4096).ravel()
    result = {
        "rmspe": rmspe(np.expm1(y_va), np.expm1(pred_log)),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1, # epochs count from 1
        "minutes": round(minutes, 1),
    }

    factor, corrected = best_correction(y_va, pred_log)
    result["factor"] = round(factor,3)
    result["rmspe_corrected"] = corrected

    return result, history, pred_log

if __name__ == "__main__":
    store, train, test = load_data(r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\kaggleComp\data")
    train = prepareFeatures(train, store)
    test = prepareFeatures(test, store)
    train, test, cat_sizes = encode_catsValues(train, test) # once, before the folds

    results = []
    for fold_num, (cutoff, val_end) in enumerate(FOLDS, start=1):
        print(f"\n==FOLD {fold_num}: cutoff {cutoff.date()} =") #Debuging
        tr, va, train_rows, val_rows = prep_fold(train, cutoff, val_end)

        results.append({"fold": fold_num, "model": "baseline",
                "rmspe": baseline_rmspe(train_rows, val_rows)})
        for name, build_fn in MODELS.items():
            print(f"\n--- {name} ---")
            result, history, pred_log = train_and_eval(build_fn, tr, va, cat_sizes)
            pd.DataFrame(history.history).to_csv(f"history_{name}_fold{fold_num}.csv", index=False)
            results.append({"fold": fold_num, "model": name, **result})
            print(result)
            keras.backend.clear_session() # free memory before the next model, had to look this one up with AI

        pd.DataFrame(results).to_csv("cv_results.csv", index=False) # save after every fold

    table = pd.DataFrame(results)
    print(table)
    print(table.groupby("model")[["rmspe", "rmspe_corrected"]].agg(["mean", "std"]))