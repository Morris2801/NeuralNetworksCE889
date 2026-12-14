import pandas as pd
import matplotlib.pyplot as plt

datasetPath = r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\2 game\Assignment Code\ce889_dataCollection_clean2.csv"

df = pd.read_csv(
    datasetPath,
    header=None,
    names=["distanceX", "distanceY", "velocityY", "velocityX"]
)

sample = df#.sample(60000, random_state=1) para ver efecto de cleaning
corr = df.corr()   

pairs = [
    ("distanceX", "velocityX"),
    ("distanceY", "velocityX"),
    ("distanceX", "velocityY"),
    ("distanceY", "velocityY"),
]

fig, ax = plt.subplots(2, 2, figsize=(10, 8))

for a, (xCol, yCol) in zip(ax.flat, pairs):
    a.scatter(sample[xCol], sample[yCol], s=1, alpha=0.08, color="#001b35")
    r = corr.loc[xCol, yCol]
    a.set_title(f"{xCol} vs {yCol}   r = {r:+.2f}")
    a.set_xlabel(xCol)
    a.set_ylabel(yCol)
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig("correlationsPostClean.png", dpi=200)
plt.show()

print("Correlaciones")
print(corr)