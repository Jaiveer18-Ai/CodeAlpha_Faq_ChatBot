# FAQ Chatbot using NLP

## Overview

This project is a beginner-friendly FAQ Chatbot built using:

- Python
- Streamlit
- NLTK
- Scikit-learn

The chatbot answers technology and programming related questions by matching the user's query with a predefined FAQ dataset.

---

## Features

- 25 technology FAQs
- NLP preprocessing using NLTK
- Tokenization
- Lowercase conversion
- Stopword removal
- TF-IDF vectorization
- Cosine similarity matching
- Chatbot-style interface
- Confidence score display
- Unknown query handling

---

## NLP Workflow

### Step 1

User enters a question.

### Step 2

Text preprocessing:

- Convert to lowercase
- Tokenize text
- Remove stopwords

### Step 3

Convert text into TF-IDF vectors.

### Step 4

Calculate cosine similarity between user query and stored FAQs.

### Step 5

Return the answer with highest similarity score.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run

```bash
streamlit run app.py
```

---

## Example Questions

- What is Python?
- What is Git?
- What is Machine Learning?
- What is an API?
- What is SQL?

---

## Future Improvements

- Larger FAQ database
- Category filtering
- Voice input
- Multiple knowledge domains

---

## Author

Your Name

AI Internship Project
