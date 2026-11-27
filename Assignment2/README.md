# Regression Task with MLP (PyTorch)

## Project Overview
This project implements a Multi-Layer Perceptron (MLP) neural network to solve a regression task. The primary objective is to approximate an unknown continuous function that takes four input features (\(x, y, z, t\)) and produces two output labels (\(F, G\)). The provided dataset contains 1,000,000 samples, each consisting of four input variables and two target values. The entire pipeline, from data preprocessing to model training, evaluation, and result analysis, has been developed modularly using the PyTorch deep learning framework.

## Project Structure
The codebase is organized into several independent modules to ensure maintainability, reusability, and ease of debugging. The key files are as follows:

- `dataset_load.py`: This module is responsible for loading the main dataset from a CSV file, separating the features from the labels, applying standardization (StandardScaler), and splitting the data into three distinct sets: Training (80%), Validation (10%), and Testing (10%). It also constructs the necessary PyTorch DataLoaders for batch processing.
- `model_structure.py`: This file defines the `MLP` class in a dynamic and flexible manner. It allows the user to easily configure the number of hidden layers, the number of neurons per layer, and the activation function. This flexibility enables the same class to be used for both the primary model of the project and the specific model required in the final task.
- `main.py`: This is the primary training script. It initializes the model, trains it using the Adam optimizer and Mean Squared Error (MSE) loss function, plots the Loss versus Epoch curves, calculates evaluation metrics (R², MAE, MSE, RMSE), and finally saves the trained model weights (`model.pth`) along with the fitted scalers (`scaler_X.pkl` and `scaler_y.pkl`).
- `load_model.py`: A simple utility module containing a function to load the saved model weights from `model.pth`.
- `secondary_loader.py`: This module handles the loading and preparation of the secondary dataset. It applies the previously saved scalers from the first dataset to ensure consistency.
- `secondary_evalution.py`: An independent evaluation script that loads the trained model and evaluates its performance on the secondary dataset, specifically designed to analyze the effects of distribution shift.
- `min_train_size.py`: This script addresses the final task of the assignment. It implements an incremental loop to find the minimum training set size required to achieve an R² score greater than 0.9 on the test set, using a model with two hidden layers of 50 neurons and the SiLU activation function.

## Prerequisites and Installation
To run this project, you need to have Python and the required libraries installed. The dependencies are listed in the `requirements.txt` file. You can install them automatically by running the following command in your terminal:
pip install -r requirements.txt

## Model Architecture and Hyperparameters
The primary model consists of 4 input neurons, two hidden layers with 64 neurons each, and 2 output neurons. The ReLU activation function is used in the hidden layers, while the output layer is linear. The key training hyperparameters are:
- **Optimizer:** Adam
- **Learning Rate:** 0.001
- **Loss Function:** Mean Squared Error (MSE)
- **Number of Epochs:** 50
- **Batch Size:** 64
- **Data Split:** 80% Train, 10% Validation, 10% Test

## How to Run
You can execute different parts of the project using the following terminal commands:
python main.py                 (Trains the primary model and saves outputs)
python secondary_evalution.py  (Evaluates the model on the secondary dataset)
python min_train_size.py       (Searches for the minimum training set size)

## Outputs
Upon successful execution of `main.py`, the following files will be generated in the project directory:
- `model.pth`: The trained weights of the primary model.
- `scaler_X.pkl` and `scaler_y.pkl`: The saved scalers for use in the secondary dataset evaluation.
- The Loss and Fitness plots will be displayed interactively during execution.

## Implementation Notes and Result Analysis
A critical implementation note is the prevention of data leakage. The `StandardScaler` is fitted **only** on the training data and then used to transform the validation and test sets. Furthermore, a three-way split was adopted to ensure the test set remains completely untouched during the training process.

When evaluating the model on the secondary dataset, the performance was extremely poor (\(R^2 pprox -8.7 	imes 10^6\)). Data analysis revealed a severe **Distribution Shift**. The mean of the input features in the secondary dataset was around 4-5, whereas it was around zero in the primary dataset. Because the scaler was fitted on the primary dataset, the transformed inputs of the secondary dataset fell outside the range the model had seen during training (Out-of-Distribution). This mismatch caused the model to produce random and meaningless predictions, highlighting the sensitivity of neural networks to extrapolation and distribution shifts.

Finally, for the last task, it was determined that a minimum of **50,000** training samples is required to achieve an \(R^2 > 0.9\) using the 50-50 SiLU architecture. This demonstrates that neural networks require a sufficient amount of data to learn complex patterns effectively.
