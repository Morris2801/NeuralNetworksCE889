from neuronFinal import Neuron, Layer, Network

class NeuralNetHolder:

    def __init__(self):
        super().__init__()

    
    def predict(self, input_row):
        #print(input_row, type(input_row), type(input_row[0])) why is this a string????????????????????
        processedInput = input_row.split(",")
        for i in range(2): 
            processedInput[i] = float(processedInput[i])
        
        ##setup---------------------------
        alpha = 0.1 # momentum
        lambHidden = 0.8 # labmda
        lambOutput = 0.75
        biasHidden = 1
        biasOutput = 1
        eta = 0.05 #learning rate

        ##newtork
        inputLayer = Layer(2)
        hiddenLayer = Layer(20, activation_fn=Neuron.activation_f_sigmoid, lamb=lambHidden,bias= biasHidden)
        outputLayer = Layer(2, bias=biasOutput)
        netTest = Network(inputLayer, hiddenLayer, outputLayer, eta, alpha)
        for i in range(len(netTest.layers)-1):
            netTest.fullyConnect(netTest.layers[i], netTest.layers[i+1])

        netTest.loadWeights("THIRDOUTPUT.json")
        result = netTest.predict(processedInput)
        return [result[1], result[0]]