'''
Title: assessmentWork.py
Function: implementation environment for usage of classes in neuron.py 
Contains: Script used to generate weights, training graph
'''

from neuron import Neuron, Layer, Network
import random as rd
import matplotlib.pyplot as plt
import csv

##data loading ----------------
datasetPath =r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\2 game\Assignment Code\ce889_dataCollection_clean3.csv" 
dataset = []
with open(datasetPath,"r") as file:
    reader = csv.reader(file)
    for row in reader: 
        inputs = [float(row[0]), float(row[1])]
        targets= [float(row[2]),float(row[3])]
        dataset.append((inputs, targets))
print(f"Dataset loaded = {len(dataset)} rows")

rd.seed(10) #repetitibilidad
rd.shuffle(dataset) #already done in train() method but doesn't make a difference shuffling again
num_rows = len(dataset)
trainEnd = int(num_rows *0.7)  #70% for training (index)
validEnd = int(num_rows *0.85) #15% for validation (iindex)
trainSet = dataset[:trainEnd] #subset creation
validSet = dataset[trainEnd:validEnd] #subset creation
testSet  = dataset[validEnd:] #subset creation


##Setup---------------------------
alpha = 0.1 # momentum
lambHidden = 0.8 # labmda
lambOutput = 0.75 #not really used since output is linear but this remained from other tests carried out
biasHidden = 1
biasOutput = 1
eta = 0.03 #learning rate
hidden_neurons = 16
max_epochs = 100
output_freq = 2 # During training, see epoch progress every X epochs printed
patience = 15 # Max epochs without improvement -> break
min_dif = 0.00001 #improvement threshold

##Network
input_layer = Layer(2)
hidden_layer = Layer(hidden_neurons, activation_fn=Neuron.activation_f_sigmoid, lamb=lambHidden,bias= biasHidden)
output_layer = Layer(2, bias=biasOutput)
netTest = Network(input_layer, hidden_layer, output_layer, eta, alpha)
for i in range(len(netTest.layers)-1):
    netTest.fully_connect(netTest.layers[i], netTest.layers[i+1])

##Implementation
netTest.train(trainSet, max_epochs, "another test 16N 0.03Eta 0.1Alpha CLEANED.json",output_freq,validSet, patience=patience, min_dif=min_dif)

##Results
epochs = [x[0] for x in netTest.training_SSE_Log]
trainSSE = [x[1] for x in netTest.training_SSE_Log]
validSSE = [x[1] for x in netTest.validation_SSE_Log]
testSSE = netTest.calc_sse(netTest.normalize_dataset(testSet))
print(f"Test SSE: {testSSE:.6f}")

plt.plot(epochs, trainSSE, label="Training SSE")
plt.plot(epochs, validSSE, label="Validation SSE")
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("SSE")
plt.title("Training vs Validation SSE")
plt.legend()
plt.show()