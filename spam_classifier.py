import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# Load data
data = pd.read_csv("spam.csv")

# Convert labels
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Text to numbers
cv = CountVectorizer()
X = cv.fit_transform(data['message'])
y = data['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)

print("===== EMAIL SPAM CLASSIFIER =====")
print("Model Accuracy:", round(accuracy, 2))

# User input loop
while True:
    msg = input("\nEnter message (type 'exit' to stop): ")

    if msg.lower() == 'exit':
        print("Program stopped")
        break

    # Predict
    msg_vector = cv.transform([msg])
    result = model.predict(msg_vector)[0]

    if result == 1:
        print("Result: Spam Message 🚫")
    else:
        print("Result: Normal Message  ✅")