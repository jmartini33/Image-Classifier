# scripts/predict.py
import os
import sys

# Add the parent directory to the sys.path to enable relative imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.model import L_model_forward
from utils.data_loader import load_dataset
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

def load_trained_parameters():
    # Load your saved model parameters (weights and biases)
    model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../models'))
    parameters_path = os.path.join(model_dir, 'parameters.npy')
    if not os.path.exists(parameters_path):
        raise FileNotFoundError(f"Model parameters not found at {parameters_path}")
    parameters = np.load(parameters_path, allow_pickle=True).item()
    return parameters

def preprocess_image(image_path, num_px):
    # Load image
    img = Image.open(image_path)
    img = img.resize((num_px, num_px))
    img = np.array(img)

    # Flatten and normalize the image
    img_flatten = img.reshape(1, -1).T
    img_norm = img_flatten / 255.
    
    return img_norm

def predict(image_path, parameters, num_px):
    # Preprocess the image
    img = preprocess_image(image_path, num_px)

    # Forward propagation
    probas, _ = L_model_forward(img, parameters)

    # Convert probabilities to binary predictions
    prediction = (probas > 0.5).astype(int)
    
    return prediction

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]

    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../dataset'))
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found at {data_dir}")

    _, _, _, _, classes, _, num_px, _ = load_dataset(data_dir)

    # Load trained model parameters
    parameters = load_trained_parameters()

    # Make a prediction
    prediction = predict(image_path, parameters, num_px)

    # Output the prediction
    print(f"Prediction: {prediction}")
    print(f"Predicted class: {classes[np.squeeze(prediction)]}")

    # Show the image
    img = Image.open(image_path)
    plt.imshow(img)
    plt.title(f"Predicted class: {classes[np.squeeze(prediction)]}")
    plt.show()
