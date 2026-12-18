# Medical AI Chatbot

An AI-powered medical chatbot built using Python, LangChain, FAISS, and Google Gemini.

## Features
- Answers medical questions using PDF documents.
- Uses RAG (Retrieval-Augmented Generation).
- FAISS vector database for document search.
- Streamlit web interface.

## Technologies
- Python
- LangChain
- FAISS
- Google Gemini
- Streamlit

## How to Run

1. Install dependencies:

   pip install -r requirements.txt

2. Set your Gemini API key:

   $env:GOOGLE_API_KEY = "YOUR_API_KEY"

3. Run the application:

   python -m streamlit run app.py

## Disclaimer
This chatbot is for educational purposes only. It does not replace professional medical advice.
