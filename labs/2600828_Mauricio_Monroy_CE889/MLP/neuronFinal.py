'''
Title: neuronFinal.py
Function: store classes (non-implemented) related to design of feedforward Neural network from scratch 
Contains: Neuron, Layer, Network classes and associated methods to be submitted for evaluation

Note: non-efficient implementation of neuron, so performance is quite slow
'''

import math as m
import random as rd
import json
import os

#Path to save weights 
targetDir = r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\3 NN from scratch\weights"

##Class defs----------
class Neuron:
    def __init__(self, activation_val = 0, activation_fn = None, lamb = 1, bias = 0): 
        # Defaults: instances have v=0, resort to lin.activation function without sigmoid
        self.activation_val = activation_val
        self.activation_fn = activation_fn
        self.lamb = lamb
        self.bias = bias
        self.previousdiffweight = {}   #Storing previous weights for comparison before updating values during backprop.
        self.previousdiffbias = 0  # ^Same but for bias
        self.connections = {"forward": {}, "backward":{}} 
        # ^(!) I chose to implement connections using a dictionary for each neuron instead of a "master matrix" 
        # because conceptually I found it easier to implement, but that required keeping track of both predecessors 
        # and successors. 
        # PROS: easier debugging / explainability, allow for more flexible topologies (CRUD)
        # CONS: super-slow since each operation relies on pointerchasing across nodes on graph.
        # SUPERCON: Memory gets heavily saturated since instead of storing values in matrix[layer][neuron], a new dict 
        #    2x connection logs get created (but if matrix has a lot of 0's, my implementation wins). 
        # *Though I think with forward passes the timecomp is still O(E) if E = num(connections)
        
    def activation_f_sigmoid(input_val = 0, lamb = 1): #Standard sigmoid function
        return (1/(1 + m.exp(-lamb * input_val)))

    def connect(self, target, weight):  #Redirects pointers in dictionaries to new neurons, stores dependency both ways
        self.connections["forward"][target]=weight
        target.connections["backward"][self]=weight    
    
    def activate(self):  #FORWARDPASS
        acum = self.bias  #sets bias as starting value
        for neuron, weight in self.connections["backward"].items():
            acum += neuron.activation_val * weight #Basically just loops over sums w_i * neuron_value
        if self.activation_fn:
            self.activation_val = self.activation_fn(acum, self.lamb)  #Updates value according to sigmoid
        else:
            self.activation_val = acum #Linear activationfunction
    
    def update_weights(self, delta, eta,alpha): #BACKPROP PASS
        for neuron, weight in self.connections["backward"].items():
            dw = eta * delta * neuron.activation_val   #Basic gradient descent using learningrate(eta), delta(error), val(activation from predecessor)
            dw += alpha*self.previousdiffweight.get(neuron, 0) #adds momentum (alpha) to term to speed up exploring, retrieves value from indexed neuron with get()
            new_weight = weight + dw 
            self.connections["backward"][neuron] = new_weight #weight update
            neuron.connections["forward"][self] = new_weight#weight update
            self.previousdiffweight[neuron] = dw  #tracking of previous value
        db = eta*delta+alpha*self.previousdiffbias
        self.bias += db
        self.previousdiffbias = db

class Layer: #Purpose: store n neurons in a clump to share common creation params. 
    def __init__(self, size, activation_fn = None, lamb = 1, bias =0):
        self.neurons=[] #Just a normal list
        for _ in range(size):
            self.neurons.append(Neuron(activation_fn=activation_fn, lamb = lamb, bias = bias))
    def activate(self): #O(n) without escape
        for neuron in self.neurons: 
            neuron.activate()

class Network:  #Manages network operations on a high level
    def __init__(self, input_layer, hidden_layer, output_layer, eta, alpha):
        self.layers = [input_layer, hidden_layer, output_layer]
        #This could potentially be improved to receive a list of layers instead of one by one
        #But not enough time and MLP beyond scope for this project
        self.input_layer=input_layer
        self.hidden_layer = hidden_layer
        self.output_layer = output_layer
        self.eta =eta
        self.alpha =alpha
        #Segmentation of statistics to avoid leaking data across sets
        self.inputMaxs = [] 
        self.inputMins = []
        self.outputMaxs = []
        self.outputMins = []

        self.training_SSE_Log = []
        self.validation_SSE_Log =[]

    def set_inputs(self, inputs): #Just parsing inputlist and updating neuron startingvalues
        for neuron, val in zip(self.input_layer.neurons, inputs):
            #zip() basically clumps lists together so neuron[0] and val[0] end up as (neuron[0], val[0]) single iterable
            neuron.activation_val = val
    def forward_pss(self): 
        #could have been a for loop over self.layers if self.layers[i] != inputLayer 
        # but since they're only 2 layers I could spare that unnecessary op. call on the stack
        self.hidden_layer.activate()
        self.output_layer.activate()
    def fully_connect(self, sourceLayer, targetLayer): #Basically just connect everything to everything
        #Sparse network not implemented but not necessary for this project
        for source in sourceLayer.neurons:
            for target in targetLayer.neurons:
                source.connect(target, rd.uniform(-1,1)) ####weights de -1 a 1?? TBD aún sobre rango but open to suggestions
    
    def get_ranges(self, dataset):  #over-Engineered data exploration to avoid leaking statistics
        #probably there's a Pythonic way of doing it
        num_inputs = len(dataset[0][0])
        self.inputMins = []
        self.inputMaxs =[]
        for i in range(num_inputs):
            values = []
            for inputs, _ in dataset: 
                values.append(inputs[i])
            self.inputMins.append(min(values))
            self.inputMaxs.append(max(values))
        num_outputs = len(dataset[0][1])
        self.outputMins = []
        self.outputMaxs = []
        for i in range(num_outputs):
            values = []
            for _, targets in dataset: 
                values.append(targets[i])
            self.outputMins.append(min(values))
            self.outputMaxs.append(max(values))

    def normalize(self, value, min_val, max_val): #Normalizing or values would explode (minMax norm)
        return(value-min_val) / (max_val - min_val)
    def antinormalize(self,value,min_val,max_val): #To return actual usable data to the game
        return (value * (max_val - min_val) + min_val)
    
    def normalize_dataset(self, dataset): 
        normalized =[]
        for inputs, targets in dataset: 
            norm_inputs = [self.normalize(x, self.inputMins[i], self.inputMaxs[i]) for i, x in enumerate(inputs)]
            norm_targets = [self.normalize(y, self.outputMins[i], self.outputMaxs[i]) for i, y in enumerate(targets)]
            normalized.append((norm_inputs, norm_targets))
        return normalized

    def get_weights(self):
        dataToSave = {
            "inputMins": self.inputMins, 
            "inputMaxs": self.inputMaxs,
            "outputMins": self.outputMins,
            "outputMaxs": self.outputMaxs,
            "layers": []
        }
        for layer in self.layers[1:]:
            layerData = []
            for neuron in layer.neurons:
                neuronData = {
                    "bias": neuron.bias, 
                    "weights": list(neuron.connections["backward"].values())
                }    
                layerData.append(neuronData)
            dataToSave["layers"].append(layerData)
        return dataToSave
    def save_weights(self, f):
        filepath = os.path.join(targetDir, f)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        dataToSave = self.get_weights()
        with open(filepath, "w") as f: 
            json.dump(dataToSave, f, indent = 4) #had to look this one up, first time working with jsons
    def load_weights(self, f): 
        os.makedirs(targetDir, exist_ok=True) #had to look this one up too because it was saving things everywhere except where i wanted it
        filepath = os.path.join(targetDir, f)
        with open(filepath, "r") as f: 
            data = json.load(f)
        self.inputMins = data["inputMins"]
        self.inputMaxs = data["inputMaxs"]
        self.outputMins = data["outputMins"]
        self.outputMaxs = data["outputMaxs"]
        #^overcomplicated data loading ~ load_csv (R) but column by column
        layersData = data["layers"]
        for layerData, layer in zip(layersData, self.layers[1:]):
            for neuronData, neuron in zip(layerData, layer.neurons):
                neuron.bias = neuronData["bias"]
                for source, weight in zip(neuron.connections["backward"].keys(), neuronData["weights"]):
                    neuron.connections["backward"][source] = weight
                    source.connections["forward"][neuron] = weight
        print("Weights loaded")
        #Could refactor setweights with loadweights, might do if time allows it
    def set_weights(self, data): 
        self.inputMins = data["inputMins"]
        self.inputMaxs = data["inputMaxs"]
        self.outputMins = data["outputMins"]
        self.outputMaxs = data["outputMaxs"]
        for layerData, layer in zip(data["layers"], self.layers[1:]):
            for neuronData, neuron in zip(layerData, layer.neurons):
                neuron.bias = neuronData["bias"]
                for source, weight in zip(neuron.connections["backward"].keys(), neuronData["weights"]): 
                    #Basically just getting the dictionary for each neuron and its value
                    neuron.connections["backward"][source] = weight
                    source.connections["forward"][neuron ] = weight

    
    def train(self, dataset, max_epochs, filename_to_write, epoch_freq_update=1000, validation_dataset=None, patience=5, min_dif=0.00001):
        if validation_dataset is None: #No validation set = no early stopping, so I just don't to train
            print("ValidationdatasetMISSING")
            return
        self.get_ranges(dataset) #min/max ONLY from the training set, kind of like dif between fit_transform() and fit() -> transform() (learnt in ML class)

        dataset = self.normalize_dataset(dataset)
        valid_dataset = self.normalize_dataset(validation_dataset)

        best_sse = float("inf") #Starts at infinity so the first epoch always counts as an improvement, not 0 because it would mean automatic win (figured it out by having the erro)
        best_weights = None
        same_epochs = 0 #epochs in a row without improving, compared against patience
        self.best_epoch = -1
        self.epochs_trained = 0

        self.training_SSE_Log = [] #Reset logs so every training run starts clean
        self.validation_SSE_Log = []

        for epoch in range(max_epochs):
            total_sse = 0
            rd.shuffle(dataset) #Shuffle every epoch so the net doesn't learn the order of the rows / games
            for inputs, targets in dataset: #Online learning: weights get updated after every single row
                self.set_inputs(inputs)
                self.forward_pss()
                output_deltas = []
                hidden_deltas = []
                sse = 0
                # out errors
                # Output neurons are linear, so derivative = 1 and delta is just the error
                for output, target in zip(self.output_layer.neurons, targets):
                    error = target - output.activation_val
                    sse += 0.5 * (error ** 2)
                    output_deltas.append(error)
                total_sse += sse

                # hidden errors
                # Each hidden neuron gets the output errors sent back through its forward weights,
                #   x the sigmoid derivative: lambda * h * (1-h)
                for hidden in self.hidden_layer.neurons:
                    weight_error = 0
                    for output, weight in hidden.connections["forward"].items():
                        index = self.output_layer.neurons.index(output) #Look for neuron owner of this delta
                        weight_error += output_deltas[index] * weight
                    delta = hidden.lamb * hidden.activation_val * (1-hidden.activation_val) * weight_error
                    hidden_deltas.append(delta)

                # updateWeights
                # First calc. updates, then change everything calculated before touching any weight, otherwise the hidden deltas
                #   would be using output weights that were already changed 
                for output, delta in zip(self.output_layer.neurons, output_deltas):
                    output.update_weights(delta, self.eta, self.alpha)

                for hidden, delta in zip(self.hidden_layer.neurons, hidden_deltas):
                    hidden.update_weights(delta, self.eta, self.alpha)

            val_sse = self.calc_sse(valid_dataset) #validation only gets checked once/ epoch, no updates
            self.training_SSE_Log.append([epoch, total_sse / len(dataset)]) #avg() per row for comparability
            self.validation_SSE_Log.append([epoch, val_sse])
            self.epochs_trained = epoch +1

            if val_sse < best_sse - min_dif:   #Early stop: improvement if it beats the best by > min_dif
                best_sse = val_sse
                best_weights = self.get_weights() #snapshot of the best weights so far, not the last ones
                same_epochs = 0
                state = "Learning" #For debug
                self.best_epoch = epoch
            else:
                same_epochs += 1
                state = "No improvement" #More debug

            if epoch % epoch_freq_update == 0: #Otherwise terminal explodes per epoch
               print(f"Epoch {epoch} | Training SSE: {total_sse / len(dataset):.6f} | Validation SSE: {val_sse:.6f} | {state} | Patience: {same_epochs}/{patience}")

            if same_epochs >= patience:
                print(f"Patience out, early stop at {epoch}")
                break

        self.set_weights(best_weights) # Rolback to best epoch instead of keeping the overfitted end
        print("Training end")
        self.save_weights(filename_to_write)
        return best_sse
    
    def predict(self, inputs): #ESSENTIAL FUNCTION which in essence is processed forward_pss
        inputs = [self.normalize(x, self.inputMins[i],self.inputMaxs[i] ) for i, x in enumerate(inputs) ] #same scaling as training
        self.set_inputs(inputs)
        self.forward_pss()
        values = []
        for i, neuron in enumerate(self.output_layer.neurons):
            values.append(self.antinormalize(neuron.activation_val,self.outputMins[i],self.outputMaxs[i] )) #back to game units
        return values

    def calc_sse(self, dataset): #SUMOFSQUAREERRORS Forward pass only, no backprop, so it doesn't change the weights
        #dataset has to be normalized already (train() does it)
        total_sse = 0
        for inputs, targets in dataset: 
            self.set_inputs(inputs)
            self.forward_pss()
            for output, target in zip(self.output_layer.neurons, targets): 
                error = target - output.activation_val
                total_sse += 0.5*(error**2)
        return total_sse / len(dataset) #avg() per row, same as training SSE