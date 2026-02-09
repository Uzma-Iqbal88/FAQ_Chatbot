# 🤖 AI-Based FAQ Chatbot with Generative Fallback

A sophisticated, hybrid AI Chatbot developed as part of an Artificial Intelligence internship at **CodeAlpha**. This chatbot combines traditional **Retrieval-Based NLP** with modern **Generative AI** techniques to provide a seamless and intelligent user experience.

## 🚀 Key Features

-   **Hybrid Intelligence**: Uses a dual-engine approach to answer questions.
    -   **Engine 1 (FAQ Database)**: Precise matching for predefined questions using TF-IDF and Cosine Similarity.
    -   **Engine 2 (Generative AI)**: Conversational fallback using Hugging Face's `DialoGPT` model for general queries.
-   **NLP Preprocessing**: Implements full text cleaning, including tokenization, stopword removal, and lemmatization using `NLTK`.
-   **Proactive Greeting System**: Recognizes and responds naturally to greetings like "Hi", "Hello", and "How are you?".
-   **Streamlit Interface**: A modern, responsive web UI for real-time chatting.
-   **AI Debugger**: Highlighting the source of information (FAQ vs. Generative AI) for better transparency.

---

## 🛠️ Technology Stack

-   **Language**: Python
-   **NLP Libraries**: NLTK, Scikit-learn
-   **Web Framework**: Streamlit
-   **AI Models**: Microsoft DialoGPT-medium (via Hugging Face Inference API)
-   **Data Storage**: JSON (FAQ Dataset)

---

## 📂 Project Structure

- `app.py`: The heart of the application containing the AI logic and UI.
- `faq_data.json`: The knowledge base containing predefined Q&A pairs.
- `requirements.txt`: List of dependencies required to run the project.
- `README.md`: Project documentation.

---

## 🏃 Getting Started

### 1. Prerequisites
Ensure you have Python installed, then install the required libraries:
```bash
pip install -r requirements.txt
```

### 2. Configure Hugging Face (Optional but Recommended)
To enable the "ChatGPT-like" generative features, get a free token from [Hugging Face](https://huggingface.co/settings/tokens) and paste it into `app.py`:
```python
HF_TOKEN = "your_token_here"
```

### 3. Run the App
Launch the chatbot using Streamlit:
```bash
python -m streamlit run app.py
```

---

## 🧠 How It Works

1.  **Preprocessing**: Every user input is converted to lowercase, stripped of punctuation, tokenized, and lemmatized.
2.  **Matching**: The system calculates the **TF-IDF** scores and compares the user query with the FAQ dataset using **Cosine Similarity**.
3.  **Thresholding**:
    -   If the similarity score is > 0.3, the bot returns the verified answer from the JSON database.
    -   If the score is low, the bot calls the **Hugging Face Inference API** to generate a natural language response.

---

## 🌟 Sample Questions to Try
-   *FAQ Check*: "What is NLP?"
-   *General Chat*: "How to make a Facebook account?"
-   *Greet*: "Hey! How's it going?"

---

## 📜 License
Developed for educational purposes as part of the **CodeAlpha Artificial Intelligence Internship**.
