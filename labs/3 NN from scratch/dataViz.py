'''
Title: dataViz.py
Function: Plots relationships between independent vars. and deps. (distances -> vel.) and results of hyperparams tuning if selected 
Note : whoever runs this, should check lines 26-27 since they control what will be plotted. For lack of time, I didn't build a CLI with input parsers
    After changing those values, run file (and make sure paths are correct)
'''

import pandas as pd
import matplotlib.pyplot as plt

#Original: datasetPath = r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\2 game\Assignment Code\ce889_dataCollection.csv"
datasetPath = r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\2 game\Assignment Code\ce889_dataCollection_clean2.csv"
hyperparams_results_path = r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\3 NN from scratch\weights\experiments\experiment_results.csv"

df = pd.read_csv(datasetPath,header=None,
        names=["distanceX", "distanceY", "velocityY", "velocityX"]
    )

sample = df#.sample(60000, random_state=1) para ver efecto de cleaning
corr = df.corr() #I was unsure as to the predictor's strength and was arguing we needed more data like angular vel. 
print("Correlations between variables:")
print(corr)

##
# CONTROLS HERE
##
see_dataset_plots= False #this one will take a while
show_hyperparams = True #relies on having the results .csv

if see_dataset_plots:
    pairs = [
        ("distanceX", "velocityX"),
        ("distanceY", "velocityX"),
        ("distanceX", "velocityY"),
        ("distanceY", "velocityY"),
    ]

    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    for a, (xCol, yCol) in zip(ax.flat, pairs):
        a.scatter(sample[xCol], sample[yCol], alpha=0.08, color="#001b35")
        r = corr.loc[xCol, yCol] #which is a label from the correlation table from corr()
        a.set_title(f"{xCol} vs {yCol}   r = {r:+.2f}")
        a.set_xlabel(xCol)
        a.set_ylabel(yCol)
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    plt.tight_layout()
    #Originaldataset: plot.savefig("correlationsPreClean.png")
    plt.savefig("correlationsPostClean.png")
    plt.show()



if show_hyperparams: 
    df = pd.read_csv(hyperparams_results_path)
    alphas = sorted(df["Alpha"].unique())
    hidden_sizes = sorted(df["Hidden Neurons"].unique())

    fig, axes = plt.subplots(1,len(alphas), sharey=True)
    for ax, alpha in zip(axes, alphas):
        for n in hidden_sizes: 
            rows = df[(df["Alpha"] == alpha) & (df["Hidden Neurons"]==n)]
            ax.plot(rows["Eta"], rows["Best Validation SSE"], marker="o", label=f"{n} neurons")
        ax.set_title(f"Momentum = {alpha}")
        ax.set_xlabel("Learning rate(eta)")
        ax.grid(True)
    axes[0].set_ylabel("Best ValSSE")
    axes[0].legend()
    plt.show()