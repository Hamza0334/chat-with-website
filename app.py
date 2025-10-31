import streamlit as st
from PIL import Image
import asyncio
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents.stuff import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
import base64

# Load environment variables
load_dotenv()

# Set USER_AGENT for web requests
os.environ["USER_AGENT"] = os.getenv(
    "USER_AGENT",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0 Safari/537.36"
)

# Fix: ensure event loop exists
try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())


# Convert image to base64
def encode_img(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()
    

img_path = "C:\\Users\\user\\OneDrive\\Desktop\\Data Crumb\\capstone project\\project-2\\download (1).jpg"
icon_base64 = encode_img(img_path)

# Streamlit app config
st.set_page_config(
    page_title="Chat with Website",
    page_icon=f"data:image/png;base64,{icon_base64}"
)

# Custom CSS
st.markdown(
    """
    <style>
      .stApp {
    background-color: #0D1117;  /* dark background */
    color: #E5E5E5;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    /* Sidebar: gradient and more vibrant */
    [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1B2735, #0F1926);  /* darker top, vibrant bottom */
    color: #E5E5E5;
    padding: 20px;
    border-radius: 0 20px 20px 0;
    box-shadow: 4px 0 20px rgba(0,0,0,0.6);
    }

    /* Sidebar buttons */
    [data-testid="stSidebar"] button {
    background: linear-gradient(135deg, #4C9AFF, #1F6FEB); /* attractive gradient */
    color: white;
    border-radius: 14px;
    border: none;
    padding: 10px 18px;
    font-weight: 600;
    transition: all 0.3s ease-in-out;
    box-shadow: 0 4px 10px rgba(0,0,0,0.25);
    }
    [data-testid="stSidebar"] button:hover {
    background: linear-gradient(135deg, #1F6FEB, #4C9AFF);
    transform: scale(1.05);
    }
    /* Sidebar inputs: elegant and readable */
    [data-testid="stSidebar"] textarea,
    [data-testid="stSidebar"] input {
    background: #16202A;  /* distinct from sidebar but still dark */
    color: #E5E5E5;
    border-radius: 12px;
    border: 1px solid #4C9AFF;  /* accent border */
    padding: 8px;
    font-size: 14px;
    }
    .chat-box {
        padding: 14px 18px;
        border-radius: 18px;
        margin: 10px 0;
        max-width: 75%;
        word-wrap: break-word;
        font-size: 15px;
        line-height: 1.4;
        box-shadow: 0px 3px 6px rgba(0,0,0,0.1);
        animation: fadeIn 0.4s ease-in-out;
    }
    /* User message box: vibrant purple-pink gradient */
    .user-box {
        background: linear-gradient(135deg, #8B5CF6, #EC4899);  /* purple → pink */
        color: #ffffff;  /* white text */
        margin-left: auto;
        text-align: right;
        border-radius: 18px;
        padding: 14px 18px;
        max-width: 75%;
        word-wrap: break-word;
        box-shadow: 0px 4px 12px rgba(0, 0, 0, 0.2);
    }
    /* Bot message box: vibrant teal-green gradient */
    .bot-box {
        background: linear-gradient(135deg, #14B8A6, #22D3EE);  /* teal → cyan */
        color: #0F172A;  /* dark text */
        margin-right: auto;
        text-align: left;
        border-radius: 18px;
        padding: 14px 18px;
        max-width: 75%;
        word-wrap: break-word;
        box-shadow: 0px 4px 12px rgba(0, 0, 0, 0.2);
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
     /* Remove white space (header and menu) and make background same as app */
    header[data-testid="stHeader"] {
        background-color: #0D1117;
        padding: 0;
    }

    #MainMenu {
        visibility: hidden;  /* hides the hamburger menu */
    }

    div[data-testid="stToolbar"] {
        background-color: #0D1117;
        padding: 0;
    }

    /* Bottom white space */
    .stBottom {
        background-color: #0D1117;
        padding: 0;
    }

    /* Ensure main container touches top and bottom */
    section[data-testid="stAppScrollToBottomContainer"] {
        padding-top: 0;
        padding-bottom: 0;
    }
     /* Make the footer full width */
    .stBottom, 
    .stBottom > div, 
    [data-testid="stBottomBlockContainer"] {
        width: 100% !important;      
        max-width: 100% !important;  
        margin: 0 !important;        
        padding: 0 !important;       
        background-color: #0D1117 !important; 
    }

    /* Center the chat input container with limited width and bottom spacing */
    .stChatInput {
        max-width: 600px !important;  /* limit width */
        margin: 20px auto 40px auto !important; /* top 20px, bottom 40px, center horizontally */
    }

    /* Text area inside chat input */
    .stChatInput textarea {
        width: 100% !important;       /* fill the container */
        box-sizing: border-box;       /* include padding in width */
    }
        
    </style>
    """,
    unsafe_allow_html=True
)
# Sidebar icon image 
st.sidebar.markdown(
    f"""
    <div style="display: flex; align-items: center;">
        <img src="data:image/png;base64,{icon_base64}" width="28" style="margin-right:10px; border-radius:50%;">
        <h2 style="margin:0; font-size:20px;">Website Chatbot</h2>
    </div>
    """,
    unsafe_allow_html=True
)

# Sidebar input
urls_input = st.sidebar.text_area(
    "Enter website URLs",
    "https://datacrumbs.org/\nhttps://datacrumbs.org/our-courses/\nhttps://datacrumbs.org/nexusbot-main/\nhttps://datacrumbs.org/about-us/\nhttps://datacrumbs.org/contact-us/"
)

# Convert entered text into a list of URLs
urls = [u.strip() for u in urls_input.splitlines() if u.strip()]

load_button = st.sidebar.button("Load URLs")
clear_button = st.sidebar.button("Clear Chat")

# Session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None

# Clear chat
if clear_button:
    st.session_state.chat_history = []
    st.session_state.retriever = None
    st.sidebar.success("Chat history cleared!")

# Load URLs (only once, with User-Agent)
if load_button and urls:
    with st.spinner("Loading website content..."):
        loader = WebBaseLoader(
        urls,
        requests_kwargs={"headers": {"User-Agent": os.environ["USER_AGENT"]},
                         "timeout": 30}
        )
        docs = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
        docs = text_splitter.split_documents(docs)

        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        vectordb = Chroma.from_documents(documents=docs, embedding=embeddings)
        st.session_state.retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 8})

        st.sidebar.success("URLs loaded successfully!")

# Main image
image = Image.open("C:\\Users\\user\\OneDrive\\Desktop\\Data Crumb\\capstone project\\project-2\\download (1).jpg")
st.image(image, width=300)

# Title
st.title("Talk with Website ")

# Chat input
if st.session_state.retriever:
    user_query = st.chat_input("🔎 Ask your question about the website...")

    if user_query:
        # LLM
        llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.5, max_output_tokens=500)

        # Prompt
        system_prompt = """You are a helpful AI assistant. Use the following pieces of context to answer the question.
        If you don't know, just say you don't know.
        {context}"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])

        # Chain
        question_answering_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
        rag_chain = create_retrieval_chain(st.session_state.retriever, question_answering_chain)
        response = rag_chain.invoke({"input": user_query})

        # Save to history
        st.session_state.chat_history.append(
            {"question": user_query, "answer": response['answer']}
        )

# Display chat
for chat in st.session_state.chat_history:
    st.markdown(
    f"""
    <div class='chat-box user-box' 
         style='width: fit-content; max-width: 75%; margin-left:auto;'>
        {chat['question']}
    </div>
    """,
    unsafe_allow_html=True
)

    # Bot answer (left side, with image icon)
    st.markdown(
        f"""
        <div class='chat-box bot-box' style="display: flex; align-items: flex-start;">
            <img src="data:image/png;base64,{icon_base64}" width="30" 
                style="margin-right:10px; border-radius:50%;">
            <div>{chat['answer']}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

if not st.session_state.retriever:
    st.info("Enter website URLs in the sidebar and click **Load URLs** to get started.")
