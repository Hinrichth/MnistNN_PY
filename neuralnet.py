from numpy import dot, multiply as mult, power, exp, argmax, frompyfunc as ffunc, vectorize as vec
from numpy.random import normal as rand
from time import time
import numpy as np

def sig(z):
    """
    Computes the sigmoid activation function.

    Parameters
    ----------
    z : float or numpy array
        The input value or array.

    Returns
    -------
    float or numpy array
        The sigmoid-transformed value.
    """
    return 1 / (1 + exp(-z))

class Network:
    """
    A simple neural network with backpropagation.

    This class implements a neural network with one or more hidden layers.
    It supports both batch and single-instance training using backpropagation with the sigmoid activation function.

    Attributes
    ----------
    batch : int, default=1 
        The batch size for training (default is instance-based training).
    nodes : list of int
        A list containing the number of nodes in each layer.
    nweights : int
        The number of weight matrices (equal to the number of layers - 1).
    weights : list of numpy arrays
        A list of weight matrices, where each matrix connects two adjacent layers.

    Methods
    -------
    evaluate(data):
        Computes the network’s output for a given input.
        Propagates the input through all layers and returns activations at each stage.

    backprop(train, target, l_rate):
        Trains the network using backpropagation. If batch size > 1, training is done in mini-batches.
        Otherwise, it performs instance-based weight updates.

    test(data, target):
        Evaluates the network's classification performance. Compares predicted labels to the correct
        labels and returns a tuple (correct_predictions, total_samples).
    """

    batch = 1
    
    def __init__(self, inputnodes, hiddennodes, finalnodes):
        """
        Initializes the neural network with the specified layer structure.

        Parameters
        ----------

        inputnodes : int
            Number of nodes in the input layer.
        hiddennodes : int or tuple of int
            Number of nodes in the hidden layer(s).
            If an integer is provided, a single hidden layer is created.
            If a list is provided, multiple hidden layers are created.
        finalnodes : int 
            Number of nodes in the output layer.
        """
        self.nodes = [inputnodes]
        self.nodes.extend([hiddennodes] if type(hiddennodes) == type(1) else hiddennodes)
        self.nodes.append(finalnodes)
        self.nweights = len(self.nodes) - 1 
        self.weights = [rand(0.0,power(self.nodes[i+1],-0.5),(self.nodes[i+1],self.nodes[i])) for i in range(self.nweights) ]


    def __prop(self, data, i):
        """
        Performs forward propagation for a single layer.

        Parameters
        ----------
        data : numpy array
            Input data or activations from the previous layer.
        i : int
            Index of the weight matrix to apply.

        Returns
        -------
        numpy array
            Activations of the current layer after applying the sigmoid function.
        """
        return sig(dot(self.weights[i], data))


    def evaluate(self, data):
        """
        Performs forward propagation through the entire network.

        Parameters
        ----------
        data : numpy array 
            Input data to be evaluated.

        Returns
        -------
        tuple of numpy arrays
            The activations at each layer.
        """
        res =  [self.__prop(data,0)] 
        [res.append(self.__prop(res[i-1],i)) for i in range(1,self.nweights)]
        return tuple(res)
    
    
    def __bpropbatch(self, batch, target, l_rate):
        """
        Performs batch-wise backpropagation to update weights.

        Parameters
        ----------
        batch : numpy array
            The batch of input data.
        target : numpy array
            The corresponding target values.
        l_rate : float
            The learning rate.
        """
        result = self.evaluate(batch.T)
        err = [target - result[-1].T]
        [err.append(dot(err[i], self.weights[-1-i])) for i in range(self.nweights-1)]
        for i, w in enumerate(self.weights):
            tmp = err[-i-1].T * result[i] * (1-result[i])
            self.weights[i] += l_rate / len(batch) * np.dot(tmp, result[i-1].T if i else batch)


    def backprop(self, train, target, l_rate):
        """
        Trains the network using backpropagation.

        Supports both mini-batch training (if `batch > 1`) and instance-based training.

        Parameters
        ----------
        train : numpy array
            Training data.
        target : numpy array
            Target labels.
        l_rate : float
            Learning rate.
        """ 
        if self.batch > 1:
            idx = 0
            for i in range(self.batch,len(train),self.batch):
                self.__bpropbatch(train[idx:idx+self.batch], target[idx:idx+self.batch], 2.5 * l_rate)
                idx = i
            return
        for i, data in enumerate(train):
            
            result2 = self.evaluate(data)
            err2 = [target[i] - result2[-1]]
            [err2.append(dot(err2[i], self.weights[-1-i])) for i in range(self.nweights-1)]
            for j, w in enumerate(self.weights):
                tmp = err2[self.nweights-1-j] * result2[j] * (1-result2[j])
                w += l_rate * np.outer(tmp , result2[j-1] if j else data)
        

    def test(self, data, target):
        """
        Evaluates the network's performance on test data.

        Parameter
        ---------
        data : numpy array
            Input test data.
        target : numpy array
            Correct target labels.

        Returns
        -------
        tuple
            number of correct predictions, total number of samples).
        """
        return (np.sum(target.argmax(axis=1) == self.evaluate(data.T)[-1].T.argmax(axis=1)), len(data))



if __name__ == "__main__":
    from load_mnist import load_mnist
    from time import time
    
    subset = 30000
    batchsize = 10

    t1 = time()
    net = Network(784,100,10)
    net.batch = batchsize
    t2 = time()
    print(f"Network {net.nodes} intialized in {(t2-t1):8.3e}s")
    
    training, test = load_mnist("mnist.csv")

    t3 = time()
    print(f"{len(training[0])} training images and {len(test[0])} test images loaded in {(t3-t2):8.3e}s")
    res = net.test(test[0],test[1])
    print(f"Initial accuracy: {(res[0]/ res[1] * 100):5.2f}%")
    print(f"Backpropagation epochs over {subset} images with batchsize {batchsize}.")
    for i in range(5):
        t4 = time()
        net.backprop(training[0][:subset],training[1][:subset],0.3)
        res = net.test(test[0],test[1])
        t5 = time()
        print(f"Accuracy after {i + 1} epochs ({(t5-t4):8.3e}s): {(res[0]/ res[1] * 100):5.2f}%")
