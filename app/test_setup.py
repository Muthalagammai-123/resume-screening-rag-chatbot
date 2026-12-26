from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFaceHub
import os
from dotenv import load_dotenv

load_dotenv()
HF_TOKEN = os.environ.get("HF_TOKEN")

# Minimal test documents
texts = [
    "Alice is a Python developer with AWS experience.",
    "Bob is a Java engineer skilled in cloud infrastructure.",
    "Carol specializes in machine learning and data science."
]

# Embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
docs = [{"page_content": t} for t in texts]
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})


# LLM
llm = HuggingFaceHub(
    repo_id="google/flan-t5-large",
    huggingfacehub_api_token=HF_TOKEN,
    model_kwargs={
        "temperature": 0,
        "max_new_tokens": 128,
        "return_full_text": False
    }
)

# Test query
query = "Find resume with Python & AWS experience"
results = retriever.get_relevant_documents(query)
context = "\n".join(doc["page_content"] for doc in results)
prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
response = llm.invoke(prompt)

print("Test Query:", query)
print("Relevant Context:", context)
print("LLM Response:", response)
