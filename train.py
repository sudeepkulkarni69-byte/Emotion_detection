import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# 1. LOAD CSV FILE
# -----------------------------
print("Loading CSV file...")

df = pd.read_csv("emotions.csv")  # Your file name

# Ensure column names
df.columns = ["text", "label"]

print("Total rows loaded:", len(df))

# -----------------------------
# 2. CLEAN TEXT FUNCTION
# -----------------------------
def clean_text(t):
    if pd.isna(t):
        return ""
    t = str(t).lower()
    t = re.sub(r"http\S+|www\S+|https\S+", "", t)
    t = re.sub(r"[^a-zA-Z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

print("Cleaning text...")
df["clean"] = df["text"].apply(clean_text)

# Remove empty text rows
df = df[df["clean"].str.strip() != ""]
print("After cleaning:", len(df), "rows remain")

# -----------------------------
# 3. SPLIT DATA
# -----------------------------
X = df["clean"]
y = df["label"]

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# 4. TF-IDF VECTORIZE
# -----------------------------
print("Vectorizing text... (this may take time)")

vectorizer = TfidfVectorizer(
    max_features=50000,     # good for 400k+ rows
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------------
# 5. TRAIN MODEL
# -----------------------------
print("Training emotion classifier...")

model = LogisticRegression(
    max_iter=2000,
    n_jobs=-1,
    verbose=1
)

model.fit(X_train_vec, y_train)

# -----------------------------
# 6. TEST ACCURACY
# -----------------------------
print("Evaluating model...")
preds = model.predict(X_test_vec)
acc = accuracy_score(y_test, preds)

print("\nModel Accuracy:", acc)

# -----------------------------
# 7. SAVE MODEL & VECTORIZER
# -----------------------------
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nSaved model.pkl and vectorizer.pkl successfully!")
