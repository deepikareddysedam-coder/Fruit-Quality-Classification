# Fruit Quality Classification using VGG16

**Live app:** https://fruitqualityclassification.streamlit.app/

Classifies apples, bananas and oranges as **fresh** or **rotten** from a photo.

## Dataset
[Fruits fresh and rotten for classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification) (Kaggle).
A subset is used: 300 training and 80 test images per class, 6 classes.

## Method
1. Resize images to 224x224 and apply VGG16 preprocessing. Labels come from folder names.
2. Extract features with VGG16 pretrained on ImageNet (frozen).
3. Train a small classifier (Dense 256, Dropout 0.3, Softmax) on those features.
4. Evaluate with accuracy, a classification report and a confusion matrix.

## Results
Test accuracy: **96.67%** on 480 images. The confusion matrix is in the notebook.

## How to run
Open `Fruit_Quality_Classification.ipynb` in Google Colab and run all cells.
The last cell starts a Streamlit app and prints a temporary public link.
