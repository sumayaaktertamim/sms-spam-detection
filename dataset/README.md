# SMS Spam Detection Using Machine Learning

## Project Overview
This project uses Machine Learning to classify SMS messages as Spam or Ham (Normal).

## Dataset
- Dataset: UCI SMS Spam Collection
- Total messages after removing duplicates: 5,169
- Ham messages: 4,516
- Spam messages: 653

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Machine Learning Model
- TF-IDF Vectorization
- Logistic Regression
- Class Weight Balancing

## Model Performance
- Accuracy: Approximately 97%
- Spam Precision: 89%
- Spam Recall: 86%
- Spam F1-score: 88%

## Features
- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Text vectorization using TF-IDF
- Spam classification
- Custom SMS message prediction
- Saved trained model and vectorizer

## How to Run

1. Install the required libraries:

   `pip install -r requirements.txt`

2. Run the project:

   `python dataset/main.py`

## Example Prediction

Input: "Congratulations! You have won a free prize. Claim now!"

Output: Spam Message

Input: "Hey, are you coming to class tomorrow?"

Output: Ham Message

## Author
CSE Graduate | AI & Machine Learning Enthusiast