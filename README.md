# CIFAR-10 Classification with HoG, PCA and Classical Classifiers

Machine Learning course, University of Verona, academic year 2026/2027
Author: Melat Habtemariyam Ekubay (matriculation number VR545975)

## Overview
In this project, I classified small images into 10 classes using the CIFAR-10 dataset (a subset of 20,000 images). I extracted HoG and colour features, reduced the dimensionality with PCA, and compared kNN, SVM, and Random Forest classifiers. The best model was an SVM with an RBF kernel, which reached 61.5% accuracy on the test set. An interesting finding was that cat and dog were the hardest classes to separate.

## Dataset
CIFAR-10: 60,000 colour images of 32x32 pixels in 10 classes. This project uses a class-balanced random subset of 20,000 images, split 80/20 into 16,000 training and 4,000 test images (random seed 42).

## Method
- Features: HoG (8x8 cells) + colour histogram (8 bins per channel) = 348 features per image
- Pre-processing: StandardScaler, then PCA keeping 95% of the variance (135 components)
- Models: kNN, SVM (linear, polynomial, RBF), Random Forest
- Evaluation: 3-fold stratified cross-validation on the training set for model selection; the test set was used once for the final evaluation

## Results (test set)
| Model | Test accuracy |
|---|---|
| SVM RBF, C=10 (final model) | 0.615 |
| SVM polynomial, C=1 | 0.577 |
| Random Forest, no PCA | 0.526 |
| kNN, K=15 | 0.506 |
| LinearSVC, C=1 | 0.501 |

## Files
- `ML_CIFAR10_final.ipynb`: the full pipeline (main notebook)
- `01_data_loading.ipynb`: early exploration notebook
- `cv_results_final.csv`: cross-validation results of all models
- `test_results_final.csv`: test results
- `confusion_matrix.png`, `failure_cases.png`, `pca_variance.png`: figures
- `requirements.txt`: library versions

## How to run
1. Open `ML_CIFAR10_final.ipynb` in Google Colab (Python 3.13).
2. Install the libraries in `requirements.txt` if needed (Colab already includes most of them).
3. Run all cells from top to bottom (Runtime > Run all). The first run downloads CIFAR-10 (about 170 MB), which can be slow.
