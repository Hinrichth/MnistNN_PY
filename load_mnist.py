# ,12312, 13, 1,231,231 , 4,12,412,4 ,12,412,4 ,12 ,412, 4

TOKENSIZE = 785             # 28 * 28 pixels + 1 label
TRAININGDATASIZE = 60000    # Number of images in the mnist training set
TESTDATASIZE = 10000        # number of images in the mnist test set

import os
import numpy as np
import sys
import matplotlib.pyplot as plt
from keras.datasets import mnist

def read_line(f):
    """
    Read one line from given assumed mnist .csv file parse it.

    Parameter
    ---------
    f : filehandle

    Returns
    -------
    tuple
        numpy array of greyscale pixel values, image label.
    """
    tokens = f.readline().strip().split(",")
    if len(tokens) != TOKENSIZE: raise Exception("Wrong file format")
    return np.array([float(i) for i in tokens[:-1]]), [int(i==int(tokens[-1])) for i in range(10)]


def load_mnist(filename):
    """
    Read .csv file with mnist data and extract traing and test images/ labels.

    Parameter
    ---------
    filename: String

    Returns
    -------
    tuple
        tuple of training data and label, tuple of test data and label.
    """
    try: 
        with open(filename) as f:
            training = [read_line(f) for x in range(TRAININGDATASIZE)]
            test = [read_line(f) for x in range(TESTDATASIZE)]
        training_data, training_target = zip(*training)
        test_data, test_target = zip(*test)
        return(np.array(training_data), np.array(training_target)), (np.array(test_data), np.array(test_target))
    except:
        print("File mnist.csv not found. Fetching dataset from the internet instead!") 

    (tr_dat, tr_lbl_scalar), (te_dat, te_lbl_scalar) = mnist.load_data()

    tr_lbl_vec = np.zeros((TRAININGDATASIZE, 10))
    tr_lbl_vec[[range(TRAININGDATASIZE)],tr_lbl_scalar[:TRAININGDATASIZE]] = 1
    
    te_lbl_vec = np.zeros((TESTDATASIZE, 10))
    te_lbl_vec[range(TESTDATASIZE), te_lbl_scalar[:TESTDATASIZE]] = 1
    
    tr_dat = tr_dat.reshape(-1, 28*28)
    te_dat = te_dat.reshape(-1, 28*28)
    
    return (tr_dat.astype(np.float32) / 255, tr_lbl_vec) , (te_dat.astype(np.float32) / 255.0, te_lbl_vec)


def plot_mnist_figures(data, labels = None):
    """
    Helper function to visualy test the files correctness.
    """
    fig, axes = plt.subplots(len(data),len(data[0]))
    size = int(len(data[0][0])**0.5)
    for row in range(len(axes)):
        for col in range(len(axes[0])):
            axes[row][col].imshow([[data[row][col][l * size + j] for j in range(size)] for l in range(size) ])
            axes[row][col].axis("off")
            if not col: axes[row][col].text(-70,14,f"Number: {row}")

    plt.show()

if __name__ == "__main__":
    TRAININGDATASIZE = 80
    TESTDATASIZE = 1
    training, test = load_mnist(sys.argv[1] if (1 < len(sys.argv)) else " ")
    data_plot = [[ training[0][j] for j in range(TRAININGDATASIZE) if training[1][j][i]] for i in range(10)]
    data_plot = np.array([[i[j] for j in range(5)] for i in data_plot])
    plot_mnist_figures(data_plot)

