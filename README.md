# Data Classification Using AI

## Project 2

In this project, I built a basic machine learning classification model using Python and the Iris dataset.

The main purpose of this project was to understand how a classification model works, starting from loading the dataset to training the model and checking its performance.

## What I Did

In this project, I:

* Loaded the Iris dataset
* Checked the dataset and its classes
* Divided the data into training and testing sets
* Used 80% data for training and 20% for testing
* Scaled the features using StandardScaler
* Used K-Nearest Neighbors (KNN) for classification
* Trained the model using the training data
* Predicted the classes of the test data
* Checked the model performance using different evaluation metrics
* Created a confusion matrix to understand the predictions

## Dataset

I used the built-in Iris dataset from Scikit-learn.

The dataset contains:

* 150 samples
* 4 features
* 3 classes

The three classes are:

* Setosa
* Versicolor
* Virginica

The four features are:

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

## Train and Test Split

I divided the dataset into two parts:

* Training Data: 120 samples
* Testing Data: 30 samples

This was done using an 80:20 ratio.

## Algorithm Used

For classification, I used the **K-Nearest Neighbors (KNN)** algorithm.

I used:

**K = 5**

Before applying KNN, I used `StandardScaler` to scale the features.

## Results

After training and testing the model, I got:

**Accuracy: 93.33%**

**Weighted F1 Score: 0.9327**

The model correctly classified 28 out of 30 test samples.

The confusion matrix also helped me understand which classes were predicted correctly and where the model made mistakes.

## Tools and Libraries

I used:

* Python
* Pandas
* Matplotlib
* Scikit-learn
* VS Code

## Project Files

data classification using ai/
│
├── project2.py
├── README.md
├── project2_output.png
├── project2_output2.png
└── confusion_matrix.png

## Conclusion

This project helped me understand the basic workflow of supervised machine learning classification.

I learned how to load a dataset, split the data, scale features, train a KNN model, make predictions and evaluate the model using accuracy, F1 score and a confusion matrix.

The KNN model achieved **93.33% accuracy**, which shows that it performed well on the test data.
