
import pandas as pd

# Load the dataset
data = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Display first 5 rows
print(data.head())

# Check dataset shape
print("Dataset Shape:", data.shape)

# Check dataset information
print("\nDataset Information:")
data.info()

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Count spam and ham messages
print("\nMessage Distribution:")
print(data["label"].value_counts())

# Check duplicate messages
print("\nDuplicate Rows:")
print(data.duplicated().sum())

# Remove duplicate rows
data = data.drop_duplicates()

# Check updated dataset shape
print("\nDataset Shape After Removing Duplicates:")
print(data.shape)

# Check remaining duplicates
print("\nRemaining Duplicates:")
print(data.duplicated().sum())
# Calculate message length
data["message_length"] = data["message"].apply(len)

# Display message length statistics
print("\nMessage Length Statistics:")
print(data["message_length"].describe())
import matplotlib.pyplot as plt

# Visualize message length distribution
plt.figure(figsize=(10, 5))
plt.hist(data["message_length"], bins=50)

plt.title("Distribution of Message Length")
plt.xlabel("Message Length (Characters)")
plt.ylabel("Number of Messages")

plt.show()
# Compare message length by category
print("\nAverage Message Length by Category:")
print(data.groupby("label")["message_length"].mean())
# Visualize average message length by category
avg_length = data.groupby("label")["message_length"].mean()

avg_length.plot(kind="bar", figsize=(8, 5))

plt.title("Average Message Length: Spam vs Ham")
plt.xlabel("Message Category")
plt.ylabel("Average Length (Characters)")

plt.show()
# Calculate word count
data["word_count"] = data["message"].apply(lambda x: len(x.split()))

# Display word count statistics
print("\nWord Count Statistics:")
print(data["word_count"].describe())
# Compare average word count by category
avg_words = data.groupby("label")["word_count"].mean()

print("\nAverage Word Count by Category:")
print(avg_words)
# Visualize average word count
avg_words.plot(kind="bar", figsize=(8, 5))

plt.title("Average Word Count: Spam vs Ham")
plt.xlabel("Message Category")
plt.ylabel("Average Word Count")

plt.show()
# Convert messages to lowercase
data["clean_message"] = data["message"].str.lower()

# Display original and cleaned messages
print("\nOriginal Messages:")
print(data["message"].head())

print("\nCleaned Messages:")
print(data["clean_message"].head())
import string

# Remove punctuation from messages
data["clean_message"] = data["clean_message"].apply(
    lambda text: text.translate(str.maketrans("", "", string.punctuation))
)

print("\nMessages After Removing Punctuation:")
print(data["clean_message"].head())
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Remove stop words
data["clean_message"] = data["clean_message"].apply(
    lambda text: " ".join(
        word for word in text.split()
        if word not in ENGLISH_STOP_WORDS
    )
)

print("\nMessages After Stop Words Removal:")
print(data["clean_message"].head())
# Tokenize messages
data["tokens"] = data["clean_message"].apply(lambda text: text.split())

# Display tokenized messages
print("\nTokenized Messages:")
print(data[["clean_message", "tokens"]].head())
from sklearn.feature_extraction.text import TfidfVectorizer

# Convert text into numerical features
tfidf = TfidfVectorizer(max_features=3000)

X = tfidf.fit_transform(data["clean_message"])

print("\nTF-IDF Matrix Shape:")
print(X.shape)
# Convert labels into numerical values
y = data["label"].map({"ham": 0, "spam": 1})

# Display label distribution
print("\nTarget Variable Distribution:")
print(y.value_counts())
from sklearn.model_selection import train_test_split

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
from sklearn.linear_model import LogisticRegression

# Initialize the model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")
# Make predictions on test data
y_pred = model.predict(X_test)

# Display first 10 predictions
print("\nFirst 10 Predictions:")
print(y_pred[:10])

print("\nActual Labels:")
print(y_test.iloc[:10].values)
from sklearn.metrics import accuracy_score

# Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)
print("Accuracy Percentage:", accuracy * 100, "%")
from sklearn.metrics import classification_report

# Generate classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"]
))
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Ham", "Spam"]
)

display.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()
# Train a balanced Logistic Regression model
balanced_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

balanced_model.fit(X_train, y_train)

# Make predictions
balanced_pred = balanced_model.predict(X_test)

# Evaluate the balanced model
print("\nBalanced Model Classification Report:")
print(classification_report(
    y_test,
    balanced_pred,
    target_names=["Ham", "Spam"]
))
# Predict a custom message
def predict_message(message):
    message = message.lower()

    message = message.translate(
        str.maketrans("", "", string.punctuation)
    )

    message = " ".join(
        word for word in message.split()
        if word not in ENGLISH_STOP_WORDS
    )

    message_vector = tfidf.transform([message])

    prediction = balanced_model.predict(message_vector)

    if prediction[0] == 1:
        return "Spam Message"
    else:
        return "Ham Message"


# Test with a custom message
sample_message = "Congratulations! You have won a free prize. Claim now!"

result = predict_message(sample_message)

print("\nCustom Message:", sample_message)
print("Prediction:", result)
# Test with a normal message
sample_message = "Hey, are you coming to class tomorrow?"

result = predict_message(sample_message)

print("\nCustom Message:", sample_message)
print("Prediction:", result)
import pickle

# Save trained model
with open("spam_model.pkl", "wb") as file:
    pickle.dump(balanced_model, file)

# Save TF-IDF vectorizer
with open("tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(tfidf, file)

print("Model and Vectorizer saved successfully!")