# Cat Image Classifier

A binary image classifier built with a deep neural network implemented from scratch using NumPy, with TensorFlow used for image loading. Currently configured to classify cats vs. non-cats, but the model is generic — you can retrain it on any two image categories by replacing the dataset folders (e.g., `dogs`/`not_dogs`, `cars`/`not_cars`).

## How It Works

The model is a deep L-layer neural network (input → 20 → 7 → 5 → 1) that learns to classify images as `cats` or `not_cats`. Training uses forward/backward propagation with ReLU activations in hidden layers and sigmoid output. After training, the learned parameters are saved to a file and used by the prediction script to classify new images.

## Directory Structure

- `dataset/` - Training and test images, organized by class
  - `train/cats/` - Cat images for training
  - `train/not_cats/` - Non-cat images for training
  - `test/cats/` - Cat images for testing
  - `test/not_cats/` - Non-cat images for testing
- `models/` - Model definition and saved parameters
  - `model.py` - Neural network implementation (forward/backward propagation, cost, parameter updates)
  - `parameters.npy` - Saved trained model parameters (generated after training)
- `scripts/` - Training and prediction scripts
  - `train.py` - Trains the model and saves parameters
  - `predict.py` - Loads trained parameters and classifies a given image
- `utils/` - Utility functions
  - `data_loader.py` - Loads and preprocesses images from the dataset using TensorFlow

## Requirements

Install dependencies:
```sh
pip install -r requirements.txt
```

Requires Python 3.11+. If you have multiple Python versions installed, use `python -m pip install -r requirements.txt` to ensure packages install under the correct version.

## Usage

### 1. Prepare the Dataset

Place your images in the dataset folders:
- Cat images go in `dataset/train/cats/` and `dataset/test/cats/`
- Non-cat images go in `dataset/train/not_cats/` and `dataset/test/not_cats/`

### 2. Train the Model

```sh
python scripts/train.py
```

This will:
- Load and preprocess all training/test images (resized to 64x64)
- Train the neural network for 2500 iterations
- Print the cost every 100 iterations so you can monitor progress
- Display a cost plot showing the learning curve
- Save the trained parameters to `models/parameters.npy`

### 3. Make Predictions

```sh
python scripts/predict.py ./dataset/test/cats/cat1.jpg
```

Replace the path with any image you want to classify. The script will output the predicted class (`cats` or `not_cats`) and display the image.

**Note:** Images must be provided with the full path including the subfolder (e.g., `./dataset/test/cats/cat1.jpg`, not `./dataset/test/cat1.jpg`).

## Resetting the Model

To retrain from scratch, delete the saved parameters and run training again:

```sh
del models\parameters.npy
python scripts/train.py
```

This will reinitialize all weights randomly and train a new model. The old parameters are overwritten when training completes.
