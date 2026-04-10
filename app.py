from utils.load_documents import load_documents
from utils.split_documents import split_documents
from utils.create_vector_db import create_vector_db
from utils.qa_chain import create_qa_chain

# Load documents
docs = load_documents()

# Split documents
chunks = split_documents(docs)

# Create vector database
vector_db = create_vector_db(chunks)

# Create QA system
ask_question = create_qa_chain(vector_db)

# Ask a question
question = "What are symptoms of malaria?"

answer = ask_question(question)

print(answer)