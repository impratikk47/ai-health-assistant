import streamlit as st
from utils.load_documents import load_documents
from utils.split_documents import split_documents
from utils.create_vector_db import create_vector_db
from utils.qa_chain import create_qa_chain

st.title("🩺 AI Health Assistant")

st.write("Ask health-related questions based on trusted medical documents.")

# Cache the AI system so it loads only once
@st.cache_resource
def load_ai():

    docs = load_documents()
    chunks = split_documents(docs)
    vector_db = create_vector_db(chunks)
    ask_question = create_qa_chain(vector_db)

    return ask_question


ask_question = load_ai()

question = st.text_input("Ask your question:")

if st.button("Get Answer"):

    if question:
        answer = ask_question(question)

        st.markdown("### Answer")
        st.markdown(answer)