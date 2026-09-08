import numpy as np


def relu(x):
    return np.maximum(0, x)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def get_input_data():
    in_num = int(input("enter your data count: "))
    d_storage = []
    for _ in range(in_num):
        data = float(input("enter your data as numbers: "))
        d_storage.append(data)
    return np.array(d_storage), in_num


def build_layer(input_vec, input_size, neural_num):
    """
    Builds ONE layer: weight matrix shape (in_size, neural_num),
    bias vector shape (neural_num,).
    Returns the layer's activated output vector, shape (neural_num,).
    """
    W = np.random.randn(input_size, neural_num)   # one weight column per neuron
    b = np.random.randn(neural_num)             # one bias per neuron

    Z = input_vec @ W + b        # shape: (neural_num,)
    A = relu(Z)                  # activation applied to the WHOLE layer at once
    return A


def build_network(input_vec, in_num, layer_num):
    current_output = input_vec
    current_size = in_num

    # hidden layers
    for layer in range(layer_num):
        neural_num = int(input(f"enter how many neurons in layer {layer + 1}: "))
        current_output = build_layer(current_output, current_size, neural_num)
        current_size = neural_num   # next layer's input size = this layer's neuron count

    # output layer: single neuron, sigmoid activation
    W_out = np.random.randn(current_size)
    b_out = np.random.randn()
    Z_out = current_output @ W_out + b_out
    return sigmoid(Z_out)


if __name__ == "__main__":
    input_data, in_num = get_input_data()
    layer_num = int(input("enter layer count needed: "))

    result = build_network(input_data, in_num, layer_num)
    print(result)