import random as rd
from neuron import Neuron, Layer, Network
import matplotlib.pyplot as plt
import csv
import sys
import os

barlength = 30
modelsFolder = "experiments"
os.makedirs(modelsFolder, exist_ok= True)

##dataProcessing ----------------
datasetPath =r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\2 game\Assignment Code\ce889_dataCollection.csv" 
dataset = []
with open(datasetPath,"r") as file:
    reader = csv.reader(file)
    for row in reader: 
        inputs = [float(row[0]), float(row[1])]
        targets= [float(row[2]),float(row[3])]
        dataset.append((inputs, targets))
print(f"Dataset loaded = {len(dataset)} rows")

rd.seed(10) #repetitibilidad
rd.shuffle(dataset)
numRows = len(dataset)
trainEnd = int(numRows *0.7)
validEnd = int(numRows *0.85)
trainSet = dataset[:trainEnd]
validSet = dataset[trainEnd:validEnd]
testSet  = dataset[validEnd:]


def build_network(eta, alpha, hiddenNeurons=12,
                  lambHidden=0.8, biasHidden=1, biasOutput=1):

    inputLayer = Layer(2)

    hiddenLayer = Layer(
        hiddenNeurons,
        activation_fn=Neuron.activation_f_sigmoid,
        lamb=lambHidden,
        bias=biasHidden
    )

    outputLayer = Layer(2, bias=biasOutput)

    network = Network(inputLayer, hiddenLayer, outputLayer, eta, alpha)

    network.fullyConnect(inputLayer, hiddenLayer)
    network.fullyConnect(hiddenLayer, outputLayer)

    return network

# Hyperparameter combinations
etaValues = [0.01, 0.03, 0.05, 0.1]
alphaValues = [0, 0.1, 0.3]
hiddenNeuronValues = [4, 8, 12, 16]

results = []

experiment = 0
totalExperiments = (
    len(etaValues) *
    len(alphaValues) *
    len(hiddenNeuronValues)
)

# CSV results file
resultsFile = "experiment_results.csv"

with open(resultsFile, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Experiment",
        "Hidden Neurons",
        "Eta",
        "Alpha",
        "Best Validation SSE",
        "Training SSE at Best Epoch",
        "Best Epoch",
        "Epochs Trained"
    ])

for hiddenNeurons in hiddenNeuronValues:
    for eta in etaValues:
        for alpha in alphaValues:

            experiment += 1

            print(
                f"\nExperiment {experiment}/{totalExperiments}"
                f" | Neurons: {hiddenNeurons}"
                f" | Eta: {eta}"
                f" | Alpha: {alpha}"
            )

            rd.seed(10)

            network = build_network(
                eta=eta,
                alpha=alpha,
                hiddenNeurons=hiddenNeurons
            )

            bestSSE = network.train(
                dataset=trainSet,
                maxEpochs=100,
                filenameToWrite=os.path.join(
                    modelsFolder,
                    f"TUNE_N{hiddenNeurons}_"
                    f"eta{eta}_alpha{alpha}.json"
                ),
                epochFreqUpdate=10,
                validationDataset=validSet,
                patience=15,
                minDif=0.00001
            )

            bestTrainSSE = network.trainingSSELog[network.bestEpoch][1]

            results.append((
                bestSSE,
                hiddenNeurons,
                eta,
                alpha
            ))

            with open(resultsFile, "a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([
                    experiment,
                    hiddenNeurons,
                    eta,
                    alpha,
                    bestSSE,
                    bestTrainSSE,
                    network.bestEpoch,
                    network.epochsTrained
                ])

            progress = experiment / totalExperiments
            filled = int(barlength * progress)

            bar = "█" * filled + "░" * (barlength - filled)

            sys.stdout.write(
            f"\r[{bar}] {progress*100:6.2f}% "
            f"| Experiment {experiment}/{totalExperiments} "
            f"| N={hiddenNeurons} "
            f"| Eta={eta} "
            f"| Alpha={alpha}"
            )
            sys.stdout.flush()
            print("\n\nAll experiments completed successfully!")


results.sort(key=lambda x: x[0])

print("\n========== TOP 10 CONFIGURATIONS ==========")

for sse, neurons, eta, alpha in results[:10]:
    print(
        f"SSE: {sse:.8f}"
        f" | Neurons: {neurons}"
        f" | Eta: {eta}"
        f" | Alpha: {alpha}"
    )

print("\n========== BEST CONFIGURATION ==========")
print(results[0])

print(f"\nResults exported to {resultsFile}")
