# scripts/train.py
import os
import sys

# Add the parent directory to the sys.path to enable relative imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.model import initialize_parameters_deep, L_model_forward, compute_cost, L_model_backward, update_parameters
from utils.data_loader import load_dataset
import numpy as np
import matplotlib.pyplot as plt

def L_layer_model(X, Y, layers_dims, learning_rate=0.0075, num_iterations=3000, print_cost=False):
    np.random.seed(1)
    costs = []
    parameters = initialize_parameters_deep(layers_dims)

    for i in range(num_iterations):
        AL, caches = L_model_forward(X, parameters)
        cost = compute_cost(AL, Y)
        grads = L_model_backward(AL, Y, caches)
        parameters = update_parameters(parameters, grads, learning_rate)

        if print_cost and i % 100 == 0:
            print(f"Cost after iteration {i}: {cost}")
        if i % 100 == 0:
            costs.append(cost)

    return parameters, costs

def plot_costs(costs, learning_rate=0.0075):
    plt.plot(np.squeeze(costs))
    plt.ylabel('cost')
    plt.xlabel('iterations (per hundreds)')
    plt.title("Learning rate =" + str(learning_rate))
    plt.show()

if __name__ == "__main__":
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../dataset'))  # Path to your dataset directory
    train_x, train_y, test_x, test_y, classes, num_features, num_px, _ = load_dataset(data_dir)

    # Print shapes to verify
    print(f"Number of training examples: {train_x.shape[1]}")
    print(f"Number of testing examples: {test_x.shape[1]}")
    print(f"Each image is of size: ({num_px}, {num_px}, 3)")
    print(f"train_x shape: {train_x.shape}")
    print(f"train_y shape: {train_y.shape}")
    print(f"test_x shape: {test_x.shape}")
    print(f"test_y shape: {test_y.shape}")

    layers_dims = [num_features, 20, 7, 5, 1]

    parameters, costs = L_layer_model(train_x, train_y, layers_dims, learning_rate=0.001, num_iterations=2500, print_cost=True)
    plot_costs(costs)

    model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../models'))
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    # Save the trained model parameters
    np.save(os.path.join(model_dir, 'parameters.npy'), parameters)