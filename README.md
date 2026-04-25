# Chat With Website

## Overview

Chat With Website is an AI-powered web chatbot application that allows users to interact with website content through natural language conversations. The system extracts website data, processes the content, stores embeddings in a vector database, and answers user questions intelligently using Retrieval-Augmented Generation (RAG).

This project was developed as part of a Data Science learning project to demonstrate practical implementation of NLP, web scraping, semantic search, and AI chat systems.

---

## Key Features

- Chat with any website using AI  
- Extract and process website content  
- Intelligent question answering system  
- Context-aware responses  
- Semantic search with vector database  
- Clean and interactive user interface  
- Fast retrieval of relevant information  
- Real-world RAG implementation  
- User-friendly chatbot experience  

---

## Technologies Used

- Python  
- Streamlit  
- HTML5  
- CSS3  
- LangChain  
- ChromaDB  
- OpenAI / Free LLM API  
- BeautifulSoup  
- Requests  
- NLP Libraries  

---

## Python Libraries Used

- streamlit  
- langchain  
- chromadb  
- requests  
- beautifulsoup4  
- pandas  
- sentence-transformers  
- python-dotenv  

---

## How It Works

1. User enters website URL  
2. System scrapes website content  
3. Text is cleaned and chunked  
4. Embeddings are generated  
5. Data stored in ChromaDB  
6. User asks questions  
7. LangChain retrieves relevant content  
8. AI model generates accurate answer  

---

## Installation

```bash
git clone https://github.com/hamzatech/chat-with-website.git
cd chat-with-website
pip install -r requirements.txt
streamlit run app.py
