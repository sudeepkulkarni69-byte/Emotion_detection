import tkinter as tk
from tkinter import messagebox
import joblib

# Load model & vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Emotion labels
labels = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

def predict_emotion():
    text = entry.get().strip()

    if not text:
        messagebox.showwarning("Warning", "Please enter a word or sentence")
        return

    # Convert text → TF-IDF vector
    X = vectorizer.transform([text])

    # Predict
    pred = model.predict(X)[0]
    conf = model.predict_proba(X).max() * 100

    # Show result
    result_label.config(
        text=f"Emotion: {labels[pred]}\nConfidence: {conf:.2f}%"
    )

# GUI
root = tk.Tk()
root.title("AI powered Emotion Detection Framework for X Platform")
root.geometry("480x300")

tk.Label(root, text="Enter text:", font=("Arial", 14)).pack(pady=10)

entry = tk.Entry(root, font=("Arial", 14), width=40)
entry.pack(pady=10)

tk.Button(root, text="Predict Emotion", font=("Arial", 12), command=predict_emotion).pack(pady=20)

result_label = tk.Label(root, text="", font=("Arial", 14, "bold"))
result_label.pack(pady=20)

root.mainloop()
