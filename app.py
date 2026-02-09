import streamlit as st
import json
import nltk
import requests
import random
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import string

# --- NLTK CONFIG ---
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# --- CONFIGURATION ---
HF_API_URL = "https://router.huggingface.co/hf-inference/models/microsoft/DialoGPT-medium"
# SECURITY: Do not hardcode secrets. Use Streamlit Secrets or Environment Variables.
# In Streamlit Cloud, add this to 'Secrets'. Locally, you can fill it here but don't commit it.
HF_TOKEN = st.secrets.get("HF_TOKEN", "") 

# --- LOAD DATA ---
def load_data():
    with open('faq_data.json', 'r') as f:
        return json.load(f)

faq_data = load_data()
questions = [item['question'] for item in faq_data]
answers = [item['answer'] for item in faq_data]

# --- NLP PREPROCESSING ---
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    return " ".join([lemmatizer.lemmatize(w) for w in tokens if w not in stop_words])

processed_questions = [preprocess(q) for q in questions]

# --- GREETING HANDLER ---
def handle_greetings(user_input):
    greetings = ["hi", "hello", "hey", "hola", "greetings"]
    how_are_you = ["how are you", "how's it going", "how are you doing"]
    
    user_input_lower = user_input.lower().strip()
    if any(greet in user_input_lower for greet in greetings):
        return random.choice(["Hello! How can I help you today?", "Hi there! What's on your mind?", "Hey! Ready to chat?"])
    if any(q in user_input_lower for q in how_are_you):
        return "I'm doing great, thank you for asking! I'm an AI, so I'm always ready to help. How are you?"
    return None

# --- CONVERSATIONAL AI (Hugging Face) ---
def query_hf_api(payload):
    if not HF_TOKEN:
        return {"error": "No Token Provided"}
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    try:
        response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=15)
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": f"API Error {response.status_code}: {response.text}"}
    except Exception as e:
        return {"error": str(e)}

# --- THE AI ENGINE ---
def chat_engine(user_query):
    # 1. Greetings
    greeting_res = handle_greetings(user_query)
    if greeting_res:
        return greeting_res, 100, "Greeting Logic"

    # 2. FAQ Match
    p_query = preprocess(user_query)
    corpus = processed_questions + [p_query]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)
    scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])[0]
    best_idx = scores.argmax()
    confidence = scores[best_idx]
    
    if confidence > 0.3:
        return answers[best_idx], round(confidence * 100, 2), "FAQ Database"
    
    # 3. Generative Fallback
    try:
        hf_response = query_hf_api({"inputs": user_query})
        
        # DialoGPT format handling
        if isinstance(hf_response, list) and len(hf_response) > 0:
            res = hf_response[0]
            answer = res.get('generated_text', str(res))
            return answer, 0, "Generative AI"
        elif isinstance(hf_response, dict) and 'generated_text' in hf_response:
             return hf_response['generated_text'], 0, "Generative AI"
        elif isinstance(hf_response, dict) and 'error' in hf_response:
            err_msg = hf_response['error']
            # Friendly message for loading models
            if "loading" in err_msg.lower():
                est_time = hf_response.get('estimated_time', 'a few')
                return f"I'm waking up my brain! Give me about {int(est_time) if isinstance(est_time, (int, float)) else est_time} seconds and ask again. 🧠", 0, "AI Warming Up"
            return f"API is busy: {err_msg}", 0, "API Error"
    except Exception as e:
        return f"System busy. Error: {str(e)}", 0, "System Error"

    return "I'm still learning! Ask me about Python or AI.", 0, "Static Fallback"

# --- STREAMLIT UI ---
st.set_page_config(page_title="Conversational AI Bot", page_icon="💬")
st.title("💬 Conversational FAQ Chatbot")
st.markdown("I'm ready! Use FAQs or ask me anything.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Start typing..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, conf, source = chat_engine(prompt)
            st.info(f"Source: {source}")
            st.write(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
