from neuron import Neuron, Layer, Network
import random as rd
import matplotlib.pyplot as plt
import csv

##dataProcessing ----------------
datasetPath =r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\2 game\Assignment Code\ce889_dataCollection_clean2.csv" 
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


##setup---------------------------
alpha = 0.1 # momentum
lambHidden = 0.8 # labmda
lambOutput = 0.75
biasHidden = 1
biasOutput = 1
eta = 0.03 #learning rate
hiddenNeurons = 16
maxEpochs = 100
outputFreq = 2
patience = 15
minDif = 0.00001

##newtork
inputLayer = Layer(2)
hiddenLayer = Layer(hiddenNeurons, activation_fn=Neuron.activation_f_sigmoid, lamb=lambHidden,bias= biasHidden)
outputLayer = Layer(2, bias=biasOutput)
netTest = Network(inputLayer, hiddenLayer, outputLayer, eta, alpha)
for i in range(len(netTest.layers)-1):
    netTest.fullyConnect(netTest.layers[i], netTest.layers[i+1])

##Implementation
netTest.train(trainSet, maxEpochs, "TBD 16N 0.03Eta 0.1Alpha CLEANED2.json",outputFreq,validSet, patience=patience, minDif=minDif)
epochs = [x[0] for x in netTest.trainingSSELog]
trainSSE = [x[1] for x in netTest.trainingSSELog]
validSSE = [x[1] for x in netTest.validationSSELog]

plt.plot(epochs, trainSSE, label="Training SSE")
plt.plot(epochs, validSSE, label="Validation SSE")

plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("SSE")
plt.title("Training vs Validation SSE")
plt.legend()
plt.show()