# CE889 Neural Networks and Deep Learning

Coursework for **CE889 Neural Networks and Deep Learning** at the University of Essex, by Mauricio Emilio Monroy González.

The repository holds two projects:

| Project | What it is | Built with |
|---|---|---|
| [**MLP Lander**](#part-1-mlp-lander) | A multilayer perceptron written from scratch that learns to fly and land a 2D lander from my own gameplay data | Pure Python (no ML libraries) |
| [**Rossmann Sales Prediction**](#part-2-rossmann-sales-prediction-kaggle) | Deep learning models that forecast daily sales for 1,115 Rossmann stores, submitted to the [Kaggle competition](https://www.kaggle.com/competitions/rossmann-store-sales) | TensorFlow / Keras |

The final presentation for both projects is in [`labs/2600828_Mauricio_Monroy_CE889/CE889 Assignment - Mauricio Monroy.pdf`](labs/2600828_Mauricio_Monroy_CE889/).

---

## Repository structure

```
NeuralNetworksCE889/
├── kaggleComp/                      # Rossmann working folder (development copy)
│   ├── data/                        # Kaggle CSVs: train, store, test, sample_submission
│   ├── dataPrep.py                  # Loading, cleaning, feature engineering, timelines and windows
│   ├── models.py                    # CNN, LSTM, serial CNN-LSTM and parallel CNN||LSTM builders, RMSPE
│   ├── main.py                      # Single train/validation run, median baseline
│   ├── train.py                     # Chronological 2-fold cross-validation of all models
│   ├── submit.py                    # Retrains the winning model on all data, writes submission.csv
│   ├── learningCurves.py            # Plots training vs validation curves
│   ├── cv_results.csv               # Cross-validation scores per fold and model
│   └── history_*.csv, *.keras       # Training histories and saved models
│
├── labs/
│   ├── 2 game/Assignment Code/      # Lander game (provided by the module) + my NeuralNetHolder
│   ├── 3 NN from scratch/           # MLP development: network, cleaning, tuning, plots, weights
│   ├── 6 test/                      # XOR sanity check in TensorFlow (notebook)
│   └── 2600828_Mauricio_Monroy_CE889/   # Final submission bundle
│       ├── MLP/                     # Final MLP code, cleaned datasets and weights
│       ├── Deep Learning/           # Final Rossmann code, results and model
│       └── CE889 Assignment - Mauricio Monroy.pdf
│
├── curve_cnn_lstm_fold1.png         # Learning curve of the chosen hybrid
└── docs/images/                     # Figures used in this README
```

The `2600828_Mauricio_Monroy_CE889/` folder is the version that was submitted. `kaggleComp/` and `labs/3 NN from scratch/` are the working folders it came from.

---

## Getting started

### Requirements

- Python 3.10+
- `pygame` for the lander game
- `numpy`, `pandas`, `matplotlib` for data work and plots
- `scikit-learn` and `tensorflow` (Keras 3) for the Rossmann project

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install pygame numpy pandas matplotlib scikit-learn tensorflow
```

> **Note on paths:** several scripts use absolute Windows paths from my machine (for example `DATA_PATH` in `submit.py`, `load_data(...)` in `main.py`, the weights path in `NeuralNetHolder.py`, and the dataset paths at the top of the MLP scripts). Change these to your own paths before running.

---

## Part 1: MLP Lander

<p align="center"><img src="docs/images/lander_banner.png" alt="The lander sprite over the game background" width="720"></p>

The goal was to replace the human pilot of a 2D lander game with a neural network. The network takes the lander's distance to the landing pad and outputs the velocity it should fly at.

### Data

1. **Collection.** I played **2,411 games** (about **1.04M rows**) in the game's Data Collection mode. A first dataset had to be thrown away because I had played to explore the map and push the score rather than to land well, which taught the network to hover, drift right and crash.
2. **Assessment.** Plots and correlations showed weak statistical links between inputs and outputs, plus outliers and wide dispersion.
3. **Cleaning** (`dataCleaning.py`):
   - Split the log into games (a jump of more than 20 px means a new game).
   - Drop games that end hovering more than 150 px above the pad.
   - Near the pad, keep only good landings while descending (at most 7 px/frame).
   - Result: **2,264 games kept, 93.9% of rows**. That share is also my own success rate, used as the baseline.
4. **Split.** Shuffled, then 70% training (~677K rows), 15% validation and 15% testing (~156K rows each).

### Architecture

| | |
|---|---|
| Inputs (2) | X distance, Y distance to the pad |
| Hidden layer | 16 neurons, sigmoid (λ = 0.8), bias 1 |
| Outputs (2) | X velocity, Y velocity, linear activation |
| Training | Online backpropagation with momentum, weights updated after every sample, data reshuffled every epoch |
| Initial weights | Random in [-1, +1] |
| Normalisation | Min-max. Errors are computed on normalised values, and outputs are rescaled to game units only in `predict()` |

The network is built as a **graph of neurons, each with a dictionary of connections**, instead of one weight matrix. That made it easy to debug and follow, at the cost of slower training and more memory. Weights are saved to and loaded from JSON.

<p align="center"><img src="docs/images/mlp_architecture.png" alt="2-16-2 MLP: X and Y distance in, 16 sigmoid hidden neurons, X and Y velocity out" width="560"></p>

### Hyperparameter tuning

48 grid-search experiments (`hyperparameterTuning.py`) over hidden neurons, learning rate and momentum.

| Parameter | Value | How chosen |
|---|---|---|
| Hidden neurons | 16 | Grid search (lowest validation RMSE; 8 was nearly as good) |
| Learning rate η | 0.03 | Grid search |
| Momentum α | 0.1 | Grid search (little effect on average) |
| Sigmoid λ | 0.8 | Set by hand |
| Starting bias | 1 | Set by hand |
| Early stopping | Patience 15 epochs, min improvement 1e-5 | Set by hand |
| Max epochs | 100 | Set by hand (pure Python is slow) |

Main findings: 4 hidden neurons underfit (about 5% more error). Going from 8 to 16 neurons gave about 1% improvement for twice the training time. Mid-range learning rates worked best.

<p align="center"><img src="docs/images/mlp_hyperparameter_grid.png" alt="Best validation MSE against learning rate for 4, 8, 12 and 16 hidden neurons, at momentum 0.0, 0.1 and 0.3" width="760"></p>

### Results

- **Test MSE 0.0083, RMSE ≈ 0.091** (on normalised values). Early stopping never triggered, which suggests there was room to keep learning.

<p align="center"><img src="docs/images/mlp_training_curve.png" alt="Training and validation MSE over 100 epochs" width="560"></p>

- In **53 games** flown by the network, it landed successfully **75.5%** of the time, against my own **93.9%**.
- The model flies on its own but struggles when it spawns very close to the pad, and lacks my corrective instinct.

### Run it

```bash
cd "labs/2 game/Assignment Code"
python Main.py
```

Choose **Neural Network** in the menu. `NeuralNetHolder.py` builds the 2-16-2 network from `neuronFinal.py` and loads the trained weights from `weights/*.json` (set the path first, see the note above).

To retrain, run `assessmentWork.py` from `labs/2600828_Mauricio_Monroy_CE889/MLP/`. `neuronFinal.py` is the final network; `neuron.py` was the sandbox version.

---

## Part 2: Rossmann Sales Prediction (Kaggle)

Forecast daily sales for 1,115 Rossmann drugstores up to **48 days ahead** (Aug to Sep 2015). Kaggle scores submissions with **RMSPE** (root mean square percentage error).

### Data processing (`dataPrep.py`)

- **train.csv**: 1,017,209 daily rows, 1,115 stores, Jan 2013 to Jul 2015. **store.csv**: one row per store. **test.csv**: 856 stores, 48 days.
- **Key finding:** 180 stores are missing Jul to Dec 2014 (184 days). Every store is rebuilt on a full calendar with an `Observed` flag, and windows less than 50% observed are dropped.
- **Missing values:** competitor distance → 100 km (no competitor nearby); competitor opening date → treated as established, capped at 36 months; PromoInterval → `"None"` category; 11 test rows with unknown `Open` → open.
- **Features:** target `log(1 + Sales)`, `log(1 + CompetitionDistance)`, months since competitor opened, `Promo2Active`, and calendar features (weekday, month, year, month start/end). Categoricals use embeddings instead of one-hot encoding.
- **Not used:** customers on the target day (not in test.csv), closed and zero-sales days (RMSPE can't divide by 0).

### From table to sequences

1. **Timelines:** one per store, 1,115 stores × 942 days × 6 channels (Sales, Customers, Open, Promo, SchoolHoliday, Observed).
2. **Windows:** the 28 days before an anchor date, plus the target day's own features.
3. **Gap:** a random 1 to 48 day gap between window and target during training, also given as an input, so the model doesn't rely on having "yesterday".
4. **Scaling:** `StandardScaler` fitted per fold on pre-cutoff data only, to avoid leakage.

### Models (`models.py`)

Every model shares a tabular branch (embeddings + continuous features) and a fusion head (Dense 256 → Dropout 25% → Dense 64 → 1).

| Model | Temporal branch |
|---|---|
| 1D CNN | Conv1D(32, k=7) → Conv1D(32, k=3): weekly patterns and short promo bumps |
| Stacked LSTM | LSTM(64) → LSTM(64): reads days in order and remembers how patterns evolve |
| **Serial CNN → LSTM** | CNN extracts local patterns, LSTM tracks them over time |
| Parallel CNN ‖ LSTM | Both branches read the raw window side by side |

<p align="center"><img src="docs/images/cnn_lstm_topology.png" alt="Serial CNN-LSTM: 28-day history through two Conv1D and two LSTM layers, concatenated with the tabular branch, then a dense head" width="820"></p>

Training: Adam (lr 0.001, clipnorm 1.0), MSE on log sales, batch size 1024, early stopping with patience 5. Because RMSPE punishes over-prediction more, predictions are multiplied by a correction factor chosen per fold (×0.975 for the final model).

### Cross-validation (`train.py`)

Chronological 2-fold CV: train before a cutoff, validate on the next 48 days. RMSPE after the correction factor:

| Model | Fold 1 | Fold 2 | Mean |
|---|---|---|---|
| Median baseline (store × weekday × promo) | 0.141 | 0.166 | 0.154 |
| 1D CNN | 0.118 | 0.138 | 0.128 |
| Stacked LSTM | 0.116 | 0.142 | 0.129 |
| **Serial CNN → LSTM** | 0.117 | **0.135** | **0.126** |
| Parallel CNN ‖ LSTM | 0.120 | 0.136 | 0.128 |

All deep models beat the baseline by about 16%. The serial hybrid had the lowest average error, though the gaps between models are smaller than the gap between folds.

<p align="center">
  <img src="docs/images/rossmann_model_comparison.png" alt="Mean CV RMSPE per model before the correction factor" width="560"><br>
  <em>Mean CV RMSPE before the correction factor</em>
</p>

<p align="center">
  <img src="docs/images/cnn_lstm_learning_curve.png" alt="Serial CNN-LSTM learning curve, fold 1" width="560"><br>
  <em>Serial CNN → LSTM learning curve on fold 1: the best epoch is 2, and early stopping restores it</em>
</p>

### Kaggle result

| Public RMSPE | Private RMSPE |
|---|---|
| 0.10722 | **0.13311** |

Cross-validation predicted about 0.129 for this model (before the correction factor) and the private leaderboard gave 0.133, so validation was a good guide. As a late submission it has no official rank; it would have placed around #1850. Winning entries scored about 0.100 using ensembles, external data and heavy feature engineering; this model was a single hybrid trained on a laptop CPU.

### Run it

```bash
cd kaggleComp
python main.py      # one train/validation run + median baseline
python train.py     # 2-fold CV for all four models → cv_results.csv
python submit.py    # retrain serial CNN-LSTM on all data → submission.csv
```

Set the data path in each script first. The Kaggle data can be downloaded from the [competition page](https://www.kaggle.com/competitions/rossmann-store-sales/data).

### Future work

Proper hyperparameter tuning, longer and more resource-intensive training, and comparing other architectures such as autoencoders.

---

## Credits

- **Lander game:** the game framework in `labs/2 game/Assignment Code/` was provided by the CE889 module and built by **Lewis Veryard and Hugo Leon-Garza**. My contributions there are `NeuralNetHolder.py`, `neuronFinal.py` and the collected data.
- **Data:** [Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales) competition on Kaggle.
- **Libraries:** the MLP uses only the Python standard library for the network itself, with `json` for weights and `matplotlib`/`pandas` for plots and analysis. The Rossmann models use TensorFlow/Keras, scikit-learn, pandas and NumPy.
