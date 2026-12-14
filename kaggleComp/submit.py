import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.preprocessing import StandardScaler

from train import *     # brings in dataPrep + models functions, MODELS and the hyperparameters

FINAL_MODEL = "cnn_lstm"     # the hybrid that won in cv_results.csv ("cnn_lstm" if the serial one won)
DATA_PATH = r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\kaggleComp\data"


def settings_from_cv(model_name, path="cv_results.csv"):
    """Read how long to train and which correction factor to use, from the CV results."""
    cv = pd.read_csv(path)
    rows = cv[cv["model"] == model_name]
    if len(rows) == 0:
        raise ValueError(f"{model_name} is not in {path}. Run train.py with it first.")
    epochs = int(round(rows["best_epoch"].mean()))    # average best epoch over the folds
    factor = float(rows["factor"].mean())             # average correction factor over the folds
    return epochs, factor


if __name__ == "__main__":
    epochs, factor = settings_from_cv(FINAL_MODEL)
    epochs = 3
    print(f"Final model: {FINAL_MODEL}, {epochs} epochs, correction factor {factor:.3f}")

    # --- Same preparation as in cross-validation ---
    store, train, test = load_data(DATA_PATH)
    train = prepareFeatures(train, store)
    test = prepareFeatures(test, store)
    train, test, cat_sizes = encode_catsValues(train, test)

    # Cutoff = last training day (31 July 2015): the model may now use ALL history.
    # Every test window ends on that day, so the gap runs from 1 (1 Aug) to 48 (17 Sep).
    cutoff = train["Date"].max()
    timelines, store_to_row, start_date = build_timelines(train, cutoff)

    trading = (train["Open"] == 1) & (train["Sales"] > 0)
    Xs_tr, Xc_tr, Xn_tr, y_tr = build_arrays(train[trading], timelines, store_to_row,
                                             start_date, cutoff, training=True)

    # Only predict days when the store is open; closed days get 0 at the end.
    open_test = test[test["Open"] == 1]
    Xs_te, Xc_te, Xn_te, _ = build_arrays(open_test, timelines, store_to_row,
                                          start_date, cutoff, training=False)
    # training=False never drops rows, so the arrays are in the same order as open_test
    assert len(Xs_te) == len(open_test), "some test rows were dropped!"

    # Scaler fitted on the training arrays only, then applied to test
    sc = StandardScaler()
    Xn_tr[:, [2, 3]] = sc.fit_transform(Xn_tr[:, [2, 3]])
    Xn_te[:, [2, 3]] = sc.transform(Xn_te[:, [2, 3]])

    # --- Train the final model on everything ---
    keras.utils.set_random_seed(SEED)
    model = MODELS[FINAL_MODEL](cat_sizes, n_cont=Xn_tr.shape[1], output_bias=float(y_tr.mean()))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE, clipnorm=1.0),
                  loss="mse")
    # No validation data is left, so no early stopping: train for the epoch count CV found.
    model.fit(make_inputs(Xs_tr, Xc_tr, Xn_tr), y_tr, epochs=epochs, batch_size=BATCH_SIZE)
    model.save("final_model.keras")

    # --- Predict, undo the log, apply the correction factor ---
    pred_log = model.predict(make_inputs(Xs_te, Xc_te, Xn_te), batch_size=4096).ravel()
    pred = np.expm1(pred_log) * factor

    test["Sales"] = 0.0                        # closed stores sell nothing
    test.loc[test["Open"] == 1, "Sales"] = pred
    submission = test[["Id", "Sales"]].sort_values("Id")
    submission.to_csv("submission.csv", index=False)

    # --- Checks before uploading ---
    print("rows:", len(submission))                                  # expect 41088
    print("missing values:", submission["Sales"].isna().sum())       # expect 0
    print("closed days with sales > 0:", (test.loc[test["Open"] == 0, "Sales"] > 0).sum())   # expect 0
    print(submission["Sales"].describe())    # open-day values should be in the thousands