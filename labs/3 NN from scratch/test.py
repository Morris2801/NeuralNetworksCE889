import pandas as pd
import matplotlib.pyplot as plt

datasetPath = r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\2 game\Assignment Code\ce889_dataCollection.csv"

df = pd.read_csv(
    datasetPath,
    header=None,
    names=["distanceX","distanceY","velocityX","velocityY"]
)

sample = df.sample(100000)

fig, ax = plt.subplots(2,2, figsize=(10,8))

ax[0,0].scatter(sample["distanceX"], sample["velocityX"], s=2)
ax[0,0].set_title("distanceX vs velocityX")
ax[0,0].set_xlabel("distanceX")
ax[0,0].set_ylabel("velocityX")

ax[0,1].scatter(sample["distanceY"], sample["velocityX"], s=2)
ax[0,1].set_title("distanceY vs velocityX")
ax[0,1].set_xlabel("distanceY")
ax[0,1].set_ylabel("velocityX")

ax[1,0].scatter(sample["distanceX"], sample["velocityY"], s=2)
ax[1,0].set_title("distanceX vs velocityY")
ax[1,0].set_xlabel("distanceX")
ax[1,0].set_ylabel("velocityY")

ax[1,1].scatter(sample["distanceY"], sample["velocityY"], s=2)
ax[1,1].set_title("distanceY vs velocityY")
ax[1,1].set_xlabel("distanceY")
ax[1,1].set_ylabel("velocityY")

plt.tight_layout()
plt.show()



print("Correlaciones")
corr = df.corr()
print(corr)