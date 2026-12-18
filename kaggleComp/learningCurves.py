import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TITLES = {"cnn": "CNN", "lstm": "Stacked LSTM",
          "cnn_lstm": "CNN → LSTM (serial)", "cnn_lstm_parallel": "CNN || LSTM (parallel)"}


def plot_learning_curve(name, fold):
    h = pd.read_csv(r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\kaggleComp\history_cnn_lstm_fold1.csv")
    epochs = np.arange(1, len(h) + 1)

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, np.sqrt(h["loss"]), marker="o", label="Training RMSPE")
    plt.plot(epochs, np.sqrt(h["val_loss"]), marker="o", label="Validation RMSPE")

    best = h["val_loss"].idxmin() + 1 #epoch kept
    plt.axvline(best, color="grey", linestyle="--", label=f"Best epoch ({best})")

    plt.title(f"{TITLES[name]}: learning curve, fold {fold}")
    plt.xlabel("Epoch")
    plt.ylabel("RMSPE (log sales)")
    plt.xticks(epochs) # whole-number epochs on the x-axis
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_learning_curve("cnn_lstm", 1)