# AI-Powered Emotion Detection Framework for X Platform

## Project Overview

The **AI-Powered Emotion Detection Framework for X Platform** is a Python-based Machine Learning application designed to identify human emotions from text. It uses Natural Language Processing (NLP), TF-IDF (Term Frequency-Inverse Document Frequency), and a trained Machine Learning model to classify text into six different emotion categories.

The application provides a simple Graphical User Interface (GUI) developed using Tkinter, where users can enter text and receive the predicted emotion along with its confidence score.

## Features

- **Emotion Detection:** Identifies emotions from user-entered text.
- **Six Emotion Categories:** Classifies text into Sadness, Joy, Love, Anger, Fear, and Surprise.
- **Machine Learning:** Uses a trained model for emotion prediction.
- **TF-IDF Vectorization:** Converts text into numerical features for prediction.
- **Confidence Score:** Displays the prediction confidence percentage.
- **User-Friendly Interface:** Provides an interactive GUI using Python Tkinter.
- **Input Validation:** Displays a warning when the user submits empty text.

## Emotion Categories

| Label | Emotion |
|---|---|
| 0 | Sadness |
| 1 | Joy |
| 2 | Love |
| 3 | Anger |
| 4 | Fear |
| 5 | Surprise |

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Logistic Regression
- **Natural Language Processing:** NLP
- **Feature Extraction:** TF-IDF Vectorizer
- **GUI:** Tkinter
- **Model Serialization:** Joblib
- **Dataset:** emotions.csv

## Dataset

The project uses `emotions.csv`, containing 416,809 text records with two columns:

- `text`: Contains textual data.
- `label`: Contains the corresponding emotion category.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd YOUR_PROJECT_FOLDER
```

### 3. Install Required Dependencies

```bash
pip install joblib scikit-learn
```

Python's Tkinter library is also required.

### 4. Add the Trained Model Files

Place the following files in the project directory:

- `model.pkl`
- `vectorizer.pkl`

These files are required by the application to perform emotion predictions.

### 5. Run the Application

```bash
python app.py
```

## How It Works

1. The user enters a word, sentence, or text.
2. The TF-IDF vectorizer transforms the input text into numerical features.
3. The trained Machine Learning model predicts the emotion.
4. The application calculates the prediction confidence.
5. The predicted emotion and confidence percentage are displayed through the GUI.

## Project Structure

```text
AI-Emotion-Detection/
│
├── app.py
├── emotions.csv
├── model.pkl
├── vectorizer.pkl
└── README.md
```

## Future Enhancements

- Integration with the X Platform API to analyze social media posts.
- Real-time emotion detection from X posts.
- Improved prediction accuracy using advanced NLP techniques.
- Support for multiple languages.
- Emotion analysis dashboard with graphical reports.

## Author

Developed as an academic Machine Learning project.

## License

This project is developed for educational and academic purposes.
