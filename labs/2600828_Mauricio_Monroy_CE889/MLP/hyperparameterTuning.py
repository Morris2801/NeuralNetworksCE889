'''
Title: hyperParameterTuning.py
Function: for-loops that iteratively seek among predetermined values the best combinations of parameters for training 
Contains: Script that creates different NeuralNetworks from neuron.py, tries different setups, logs+plots results
'''

import random as rd
from neuron import Neuron, Layer, Network
import matplotlib.pyplot as plt
import csv
import sys
import os

modelsFolder = "experiments"
os.makedirs(modelsFolder, exist_ok= True)

##Data loading ----------------
#Future work: tune on cleaned dataset, not original with trash data but served as a compass 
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
num_rows = len(dataset)
trainEnd = int(num_rows *0.7)  #70% for training (index)
validEnd = int(num_rows *0.85) #15% for validation (iindex)
trainSet = dataset[:trainEnd] #subset creation
validSet = dataset[trainEnd:validEnd] #subset creation
testSet  = dataset[validEnd:] #subset creation

#Future work: add this function as Network.build_network? 
def build_network(eta, alpha, hiddenNeurons=12, lambHidden=0.8, biasHidden=1, biasOutput=1):
    inputLayer = Layer(2)
    hiddenLayer = Layer(hiddenNeurons, activation_fn=Neuron.activation_f_sigmoid, lamb=lambHidden, bias=biasHidden )
    outputLayer = Layer(2, bias=biasOutput)

    network = Network(inputLayer, hiddenLayer, outputLayer, eta, alpha)
    network.fully_connect(inputLayer, hiddenLayer)
    network.fully_connect(hiddenLayer, outputLayer)
    return network

# Hyperparameter combinations attempted 
etaValues = [0.01, 0.03, 0.05, 0.1]
alphaValues = [0, 0.1, 0.3]
hiddenNeuronValues = [4, 8, 12, 16] #starting at 2x count(input) ~Prof.Hagras

results = []

experiment = 0 #counter
totalExperiments = (len(etaValues) * len(alphaValues) * len(hiddenNeuronValues))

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

#O(n^3) loop, took me about 2 days (non-linear, 16 neurons were the most demanding)
#Tests every combination
for hiddenNeurons in hiddenNeuronValues:
    for eta in etaValues:
        for alpha in alphaValues:
            experiment += 1 #update count
            print(f"\nExperiment {experiment}/{totalExperiments} | Neurons: {hiddenNeurons} | Eta: {eta} | Alpha: {alpha}")

            network = build_network(eta=eta, alpha=alpha, hiddenNeurons=hiddenNeurons)
            bestSSE = network.train(dataset=trainSet, max_epochs=100, 
                                    filename_to_write=os.path.join(modelsFolder,
                                                                 f"TUNE_N{hiddenNeurons}_"
                                                                 f"eta{eta}_alpha{alpha}.json"),
                                                                 epoch_freq_update=10, validation_dataset=validSet, patience=15, min_dif=0.00001
            ) #weird indents but basically, network creation with fixed patience and minDif
            bestTrainSSE = network.training_SSE_Log[network.best_epoch][1]
            results.append((bestSSE, hiddenNeurons, eta, alpha ))

            with open(resultsFile, "a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([
                    experiment,
                    hiddenNeurons,
                    eta,
                    alpha,
                    bestSSE,
                    bestTrainSSE,
                    network.best_epoch,
                    network.epochs_trained
                ])

            progress = experiment / totalExperiments
            print(f"{progress*100:6.2f}% | Experiment {experiment}/{totalExperiments} | N={hiddenNeurons} | Eta={eta} | Alpha={alpha}")
            print("\n\nAll experiments completed")

results.sort(key=lambda x: x[0]) #Based on first column

print("\n========== Top 10 setups ==========")

for sse, neurons, eta, alpha in results[:10]:
    print(f"SSE: {sse:.8f} | Neurons: {neurons} | Eta: {eta} | Alpha: {alpha}")

print("\n========== Best config ==========")
print(results[0])
print(f"\nResults exported to {resultsFile}")
