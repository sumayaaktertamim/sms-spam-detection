# SMS Spam Detection Using Machine Learning

A beginner-friendly Machine Learning project that classifies SMS messages as **Spam** or **Ham (Normal)** using Natural Language Processing (NLP), TF-IDF, and Logistic Regression.

## Live Demo

Try the application here:

**[SMS Spam Detector – Live App](https://sms-spam-detection-nfcdm9txhkhym5zucb9lkw.streamlit.app/)**

## Project Overview

This project aims to identify unwanted or suspicious SMS messages using Machine Learning techniques.

Users can enter an SMS message into an interactive Streamlit web application and receive a prediction indicating whether the message is Spam or Ham.

## Features

- SMS message classification (Spam or Ham)
- Text preprocessing and cleaning
- TF-IDF feature extraction
- Logistic Regression classification
- Class balancing using `class_weight="balanced"`
- Model evaluation using classification metrics
- Interactive Streamlit web application
- Publicly accessible live demo

## Dataset

**Dataset:** SMS Spam Collection Dataset

- Original messages: 5,572
- Duplicate messages removed: 403
- Final dataset: 5,169 messages
- Ham messages: 4,516
- Spam messages: 653

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Pickle

## Machine Learning Workflow

1. Dataset Collection
2. Data Cleaning and Duplicate Removal
3. Exploratory Data Analysis (EDA)
4. Text Preprocessing
5. TF-IDF Vectorization
6. Train-Test Split
7. Logistic Regression Model Training
8. Model Evaluation
9. Model Saving using Pickle
10. Streamlit Web Application Development

## Model Performance

The project uses Logistic Regression with balanced class weights.

| Metric | Ham | Spam |
|---|---:|---:|
| Precision | 0.98 | 0.89 |
| Recall | 0.98 | 0.86 |
| F1-Score | 0.98 | 0.88 |

**Overall Accuracy: 97%**

The balanced model was selected because it achieved better Spam detection performance than the initial model.

## Project Structure

```text
sms-spam-detection/
│
├── dataset/
│   ├── .gitignore
│   ├── app.py
│   ├── main.py
│   ├── requirements.txt
│   └── SMSSpamCollection
│
├── spam_model.pkl
├── tfidf_vectorizer.pkl
└── README.md
```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/sumayaaktertamim/sms-spam-detection.git
```

### 2. Navigate to the Project Folder

```bash
cd sms-spam-detection
```

### 3. Install Dependencies

```bash
pip install -r dataset/requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run dataset/app.py
```

The application will open in your browser.

## Example

**Input:**

```text
Congratulations! You have won a free prize. Claim now!
```

**Expected Output:**

```text
Spam Message
```

## Limitations

- The model may misclassify some messages.
- Prediction quality depends on the training dataset.
- It may not recognize every new or unfamiliar spam pattern.

This project is developed for learning and demonstration purposes and is not intended for production-level spam filtering.

## Author

**CSE Graduate | AI & Machine Learning Enthusiast**

GitHub: [sumayaaktertamim](https://github.com/sumayaaktertamim)