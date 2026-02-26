# NumPy Sentiment Classifier

A from-scratch implementation of a Text Sentiment Analysis model built purely with NumPy. This project trains a shallow neural network (1 hidden layer) to classify text reviews into positive (+1) and negative (-1) sentiments. 

## Features
- **Custom Neural Network**: A Multi-Layer Perceptron (MLP) with 1 hidden layer containing 4 neurons, implemented strictly using manual NumPy matrix operations.
- **Backpropagation from Scratch**: Custom implementation of gradient descent, forward pass (with ReLU activation), computing loss, and backpropagation calculations.
- **NLP Text Processing Setup**: Custom tokenization including single words and bigram generation (`word1##word2`), along with structural text normalization.
- **Vocabulary Builder**: Script to extract and filter the top N (40,000) most frequent tokens from the dataset.
- **He Initialization**: Implements He initialization for ReLU activation weights to avoid vanishing/exploding gradients.

## Project Structure
- `building_vacabulary.py`: Script to process training text files, extract unigrams and bigrams, and save the top most frequent tokens to `vocab.txt`.
- `text_utilits.py`: Helper functions containing text normalization (lowercasing, punctuation spacing), n-gram tokenization, and data loading routines.
- `model.py`: The core machine learning logic. Contains the custom shallow neural network training loop (gradient descent, forward pass, loss logaddexp, backward pass) and prediction generation.
- `vocab.txt`: The generated vocabulary file.
- `train_rec_pos/` & `train_rec_neg/`: Text directories containing training datasets of positive and negative reviews respectively.
- `test_rec/`: Text directory containing test datasets used for model predictions.

## Usage

1. **Build Vocabulary**:
Run the vocabulary builder to parse your training text files and generate `vocab.txt`.
```bash
python building_vacabulary.py
```

2. **Train and Predict**:
Run the core model script. This script loads the vocabulary and training datasets, transforms text into feature vectors (Bag of Words / N-Grams), trains the custom neural network using gradient descent for 1000 epochs, and evaluates the `test_rec` dataset to output predictions.
```bash
python model.py
```
Predictions will be saved to `./test_rec/oceny_test_rec_prediction.out`.

## Requirements
- Python 3.x
- `numpy`
