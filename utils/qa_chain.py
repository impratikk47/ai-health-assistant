from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import re

def create_qa_chain(vector_db):

    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    retriever = vector_db.as_retriever(search_kwargs={"k":3})

    def ask_question(question):

        docs = retriever.invoke(question)

        context = "\n".join([doc.page_content for doc in docs])

        prompt = f"""
Use the context below to answer the question.

Context:
{context}

Question: {question}

List the symptoms.
"""

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True)

        outputs = model.generate(**inputs, max_new_tokens=120)

        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Split symptoms using common medical keywords
        symptoms = re.split(r'(?=high fever|severe headache|pain behind|muscle and joint pains|nausea|vomiting|swollen glands|rash)',
        answer,
        flags=re.IGNORECASE
    )

        cleaned = []
        for s in symptoms:
            text = s.strip()
            if text:
                cleaned.append(text)

        formatted = "\n".join([f"• {s}" for s in cleaned])

        return formatted

    return ask_question