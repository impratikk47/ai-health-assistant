import os
from langchain_community.document_loaders import PyPDFLoader

def load_documents():
    documents = []
    for file in os.listdir("data"):
        if file.endswith(".pdf"):
            path = f"data/{file}"
            loader = PyPDFLoader(path)
            docs = loader.load()
            documents.extend(docs)
    return documents