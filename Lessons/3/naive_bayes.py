
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Training data
emails = [
    "win a free prize",
    "claim your cash reward",
    "free money now",
    "you won a lottery",
    "claim your free gift",
    "team meeting tomorrow",
    "review the pull request",
    "project status update",
    "please review the document",
    "meeting with engineering team"
]

labels = [
    "spam", "spam", "spam", "spam", "spam",
    "normal", "normal", "normal", "normal", "normal"
]

# Create a processing and classification pipeline
model = make_pipeline(
    CountVectorizer(),
    MultinomialNB()
)

# Training
model.fit(emails, labels)

# Inference
new_emails = [
    "claim your free prize now",
    "review the project document"
]

predictions = model.predict(new_emails)

for email, prediction in zip(new_emails, predictions):
    print(f"{email} -> {prediction}")
