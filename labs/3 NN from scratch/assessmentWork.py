from neuron import Neuron, Layer, Network
import random as rd
import matplotlib.pyplot as plt
import csv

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


##setup---------------------------
alpha = 0.1 # momentum
lambHidden = 0.8 # labmda
lambOutput = 0.75
biasHidden = 1
biasOutput = 1
eta = 0.05 #learning rate
hiddenNeurons = 12
maxEpochs = 50
outputFreq = 1

##newtork
inputLayer = Layer(2)
hiddenLayer = Layer(hiddenNeurons, activation_fn=Neuron.activation_f_sigmoid, lamb=lambHidden,bias= biasHidden)
outputLayer = Layer(2, bias=biasOutput)
netTest = Network(inputLayer, hiddenLayer, outputLayer, eta, alpha)
for i in range(len(netTest.layers)-1):
    netTest.fullyConnect(netTest.layers[i], netTest.layers[i+1])

##Implementation
netTest.train(trainSet, maxEpochs, "FOURTHOUTPUT.json",outputFreq)
epochs = []
sses = []
for epochResults in netTest.trainingSSELog:
    epochs.append(epochResults[0])
    sses.append(epochResults[1])
plt.plot(epochs, sses)
plt.yscale('log')
plt.xlabel("Epoch")
plt.ylabel("SSE")
plt.title("Training SSE")
plt.show()


#netTest.loadWeights("THIRDOUTPUT.json")

def calcSSE(net, dataset): 
    totalSSE = 0
    for inputs, targets in dataset: 
        prediction = net.predict(inputs)
        for pred, targ in zip(prediction, targets): 
            error = targ - pred
            totalSSE += 0.5*(error**2)
    return totalSSE
trainSSE = calcSSE(netTest, trainSet)
validSSE = calcSSE(netTest, validSet)

print("Train SSE:", trainSSE)
print("Validation SSE:", validSSE)

#print(netTest.predict([-318.6815507577792,571.5982576709565]))