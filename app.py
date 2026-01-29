# ------------------------------------------------------------------------------
# Jothuel Lucas Villacís - Practical: AI Applied to Robotics
# ------------------------------------------------------------------------------


# Parameter that indicates how many chat interactions to save
MAX_HISTORY = 5

import streamlit as st
import os
import numpy as np

from backend.pdf_processor import extractText, chunkText
from backend.summarizer import generateSummary
from backend.embedder import embedChunks, getEmbeddingModel
from backend.vectordb import createIndex
from backend.llm_handler import answerQuestion
from sentence_transformers import SentenceTransformer

# ------------------------------------------------------------------------------
# app.py
#
# The interactive interface by which to access all features of the LSDatasheet.
# ------------------------------------------------------------------------------

# Page configuration
st.set_page_config(
    page_title = "Jothuel Lucas - LSDatasheet",
    layout = "centered",
    page_icon = "📄"
)

# Styling for input box, buttons and chat bubbles
st.markdown("""
    <style>
    .stTextInput>div>div>input {
        border: 2px solid #19364B;
        padding: 10px;
        border-radius: 10px;
        background-color: #f4f4f4;
        color: black;
    }
    div.stButton>button {
        background-color: #0072C6;
        color: white;
        border-radius: 8px;
        padding: 8px 20px;
        margin-top: 10px;   
    }
    .chat-bubble {
        padding: 10px 15px;
        border-radius: 15px;
        margin-bottom: 10px;
        max-width: 80%;
        word-wrap: break-word;
        color: black;
    }
    .user {
        background-color: #DCF8C6;
        margin-left: auto;
    }
    .assistant {
        background-color: #EBC6C6;
        margin-right: auto;
    }
    </style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Manages how files are uploaded for the assistant to read.
# Only accepts pdf files and shows file upload state.
# --------------------------------------------------------------------------
def manageFileUpload():
    uploaded_file = st.file_uploader("Upload your PDF file", type=["pdf"])
    if uploaded_file:

        # Check if the file is in pdf format
        if uploaded_file.type != "application/pdf":
            st.error("❌ Please upload a valid PDF file.")
            return None
        else:
            st.success("✅ File uploaded successfully!")
  
            # Save path for processing
            pdf_path = os.path.join("data/file.pdf")
            with open(pdf_path, "wb") as file:
                file.write(uploaded_file.getbuffer())
            st.session_state.pdf_uploaded = True
            return pdf_path
          
    return None

# --------------------------------------------------------------------------
# Processes user input from the input box.
# Appends both the query and response into messages and clears the user's input.
# Finds an available answer, or warns the user about not having one.
# --------------------------------------------------------------------------
def processInput():

    # Prepares the user query if one is entered
    user_msg = st.session_state.user_input.strip()
    if not user_msg:
        return
    st.session_state.messages.append({"role": "user", "content": user_msg})
    st.session_state.user_input = ""

    # Embed user question, using the same model as the chunks
    embedding_model = getEmbeddingModel()
    user_embedding = embedding_model.encode([user_msg])

    # Search FAISS index for top relevant chunks
    D, I = st.session_state.index.search(user_embedding, k=3)

    # Combine relevant chunks as context
    relevant_chunks = [st.session_state.chunks[i] for i in I[0]]
    doc_context = " ".join(relevant_chunks)

    # Gather chat history, up to MAX_HISTORY
    chat_pairs = []
    for msg in st.session_state.messages[-MAX_HISTORY*2:]:
        role = msg["role"].capitalize()
        chat_pairs.append(f"{role}: {msg['content']}")
    chat_history = "\n".join(chat_pairs)

    # Get answer from model
    answer = answerQuestion(doc_context, user_msg, chat_history)

    # Fallback message if the answer is empty or too generic
    if not answer or answer.lower().startswith("sorry"):
        answer = "I'm sorry, I couldn't find the answer in the document. Could you try asking differently or about another part of the file?"

    st.session_state.messages.append({"role": "assistant", "content": answer})

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "user_input" not in st.session_state:
    st.session_state.user_input = ""

st.title("LSDatasheet - PDF Assistant")
file_path = manageFileUpload()

if st.session_state.get("pdf_uploaded", False):
    
    # Start conversation with assistant
    if not st.session_state.messages:
        with st.spinner("Analyzing file..."):
            text = extractText(file_path)
            chunks = chunkText(text)

            # Have a summary message with some added charm
            summary = generateSummary(chunks)
            intro_text = "Welcome! Here's a summary of your file:\n\n"
            outro_text = "\n\nFeel free to ask me any questions regarding this document!"
            response = intro_text + summary + outro_text

            # Embed the chunks and create FAISS index for retrieval later
            embeddings = embedChunks(chunks)
            index = createIndex(embeddings)

            # Save index and chunks for later querying
            st.session_state.index = index
            st.session_state.chunks = chunks
        
        st.session_state.messages.append({"role": "assistant", "content": response})

    # Display conversation logs
    st.markdown("### 💬 Chat log")
    for message in st.session_state.messages:
        role = message["role"]
        css_class = "user" if role == "user" else "assistant"
        st.markdown(f'<div class="chat-bubble {css_class}">{message["content"]}</div>', unsafe_allow_html = True)

    # Input box for user queries
    col1, col2 = st.columns([6, 1])
    with col1:
        user_input = st.text_input("Ask me about the file!", key="user_input", label_visibility="collapsed", placeholder="Type your question...")
    with col2:
        st.button("Send", on_click=processInput)