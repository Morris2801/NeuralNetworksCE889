'''
Title: main.py
Function: condense functions developed in the other files for testing 
Contains: Script used to load data, prepares tables and arrays
'''

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from dataPrep import * 
from models import * 


#HYPERPARAMS
learningrate = 0.001
patience = 5
maxEpochs = 25


if __name__ == "__main__":
    
    store, train, test = load_data(r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\kaggleComp\data")

    train = prepareFeatures(train, store)
    test = prepareFeatures(test, store)

    """  timelines, store_to_row, startDate = build_timelines(train, pd.Timestamp("2015-06-13"))
    print(timelines.shape)
    print(timelines[:,:,5].mean()) """

    #Tests for windowslicing
    """ 
    idx = (pd.Timestamp("2015-06-13")- startDate).days
    w = get_window(timelines, store_to_row[1], idx)
    print(w.shape)
    print(w[:,5].sum())
    idx = (pd.Timestamp("2015-01-02")-startDate).days
    w = get_window(timelines, store_to_row[13], idx)
    print(w[:,5].sum())

    print(get_window(timelines, 0,19)) """

    cutoff = pd.Timestamp("2015-06-13")
    val_end = pd.Timestamp("2015-07-31")

    timelines, store_to_row, startDate = build_timelines(train, cutoff)  # uses raw Store numbers
    train, test, cat_sizes = encode_catsValues(train, test) #uses StoreID

    trading = (train["Open"] == 1) & (train["Sales"] > 0) # select rows after encoding
    train_rows = train[trading & (train["Date"] <= cutoff)]
    val_rows = train[trading & (train["Date"] > cutoff) & (train["Date"] <= val_end)]

    #splits on training and validation, weird notation but apparently its convention
    Xs_tr, Xc_tr, Xn_tr, y_tr = build_arrays(train_rows, timelines, store_to_row, startDate, cutoff, training=True)
    Xs_va, Xc_va, Xn_va, y_va = build_arrays(val_rows, timelines, store_to_row, startDate, cutoff, training=False)

    # do it again becasue the other scaling was only for the folds
    sc = StandardScaler()
    SCALE_COLS = [2,3]
    Xn_tr[:, SCALE_COLS] = sc.fit_transform(Xn_tr[:,SCALE_COLS])
    Xn_va[:, SCALE_COLS] = sc.transform(Xn_va[:,SCALE_COLS])

    medians = (
        train_rows
        .groupby(["StoreID", "DayOfWeek","Promo"])["Sales"] #without promo, rmspe = 0.23
        .median()
        .reset_index(name="PredSales")
    )
    val_pred = val_rows.merge(medians, on=["StoreID","DayOfWeek","Promo"], how="left")
    rsmpe_score = rmspe(val_pred["Sales"], val_pred["PredSales"])
    print(rsmpe_score) #me dio 0.14126344035966987 as baseline if we just predicted median 

    #model = build_cnn(cat_sizes, n_cont=Xn_tr.shape[1], output_bias = float(y_tr.mean()))
    #model = build_lstm(cat_sizes, n_cont=Xn_tr.shape[1], output_bias = float(y_tr.mean()))
    model = build_cnn_lstm(cat_sizes, n_cont=Xn_tr.shape[1], output_bias = float(y_tr.mean()))
    model.summary()
    model.compile(optimizer = keras.optimizers.Adam(learning_rate=learningrate, clipnorm=1),loss="mse")
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,restore_best_weights=True)
    history = model.fit(make_inputs(Xs_tr, Xc_tr, Xn_tr), y_tr, 
                        validation_data=(make_inputs(Xs_va, Xc_va, Xn_va),y_va),
                        epochs = maxEpochs, batch_size=1024, callbacks=[early])
    pred_log = model.predict(make_inputs(Xs_va, Xc_va, Xn_va), batch_size=4096).ravel() #.ravel() quita (N,1) -> (N) 
    model.save(f"{model.name}.keras")
    pd.DataFrame(history.history).to_csv(f"history_{model.name}.csv", index=False)
    print(model.name, "RMSPE:",rmspe(np.expm1(y_va), np.expm1(pred_log)))
