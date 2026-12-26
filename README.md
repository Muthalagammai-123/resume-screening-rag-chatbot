# 🤖 RAG-Based Resume Chatbot

An AI-powered Resume Chatbot built using **Retrieval-Augmented Generation (RAG)** that enables users to interact with resume documents through natural language queries. It retrieves relevant information from uploaded PDF resumes and generates context-aware responses using Large Language Models (LLMs).

## 🚀 Overview

Traditional resume screening involves manually reading lengthy documents to identify relevant skills, qualifications, and experience. This project simplifies resume analysis by combining semantic search with Generative AI.

Using **Retrieval-Augmented Generation (RAG)**, the application retrieves relevant resume content and provides answers grounded in the available document context rather than relying entirely on the LLM's internal knowledge.

## ✨ Key Features

- **PDF-Based Resume Processing:** Extracts textual content from PDF documents.
- **Intelligent Document Retrieval:** Uses FAISS vector search to retrieve relevant resume information.
- **Context-Aware Responses:** Generates answers based on retrieved document context.
- **Natural Language Interaction:** Allows users to ask questions conversationally.
- **LLM Integration:** Uses Groq API with Llama 3.3 70B for response generation.
- **Interactive Interface:** Provides a user-friendly interface built with Streamlit.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web interface |
| LangChain | RAG pipeline orchestration |
| PyPDFLoader | PDF document extraction |
| FAISS | Vector storage and similarity search |
| Groq API | LLM inference |
| Llama 3.3 70B | Context-aware response generation |

## 🏗️ System Architecture

The application follows a Retrieval-Augmented Generation workflow:

```text
       Resume PDF
           |
           ▼
    PDF Text Extraction
       (PyPDFLoader)
           |
           ▼
     Text Processing
      & Chunking
           |
           ▼
    Vector Embeddings
           |
           ▼
    FAISS Vector Store
           |
           ▼
      User Query
           |
           ▼
   Similarity Retrieval
           |
           ▼
 Retrieved Resume Context
           |
           ▼
     Groq LLM
   (Llama 3.3 70B)
           |
           ▼
    Context-Aware
       Response
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Muthalagammai-123/resume-screening-rag-chatbot.git

cd resume-screening-rag-chatbot
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Credentials

Obtain a Groq API key from [Groq Console](https://console.groq.com/).

Configure your API key using an environment variable or the configuration method expected by the application. Never commit API keys or other sensitive credentials to GitHub.

### 5. Run the Application

```bash
streamlit run app/main.py
```

The application will be available at:

```text
http://localhost:8501
```

## 📂 Project Structure

```text
resume-screening-rag-chatbot/
│
├── app/
│   ├── main.py
│   ├── test_mode.py
│   └── test_setup.py
│
├── requirements.txt
├── README.md
├── Ollama_README.md
└── .gitignore
```

## 🧠 Core Concepts

This project demonstrates practical implementation of:

- Retrieval-Augmented Generation (RAG)
- Large Language Model (LLM) integration
- Semantic Search and Vector Similarity
- Document Loading and Text Processing
- Vector Databases and Embeddings
- Prompt Engineering
- Python Application Development

## 🔮 Other Features

- Multi-resume comparison and candidate ranking.
- Automated skill and experience extraction.
- Resume-to-job-description matching.
- ATS-style resume evaluation.
- Candidate suitability scoring.
- Support for additional document formats.

## 👩‍💻 Developer

**Muthalagammai S**

Computer Science and Engineering Student | AI/ML & Full-Stack Developer

- GitHub: [Muthalagammai-123](https://github.com/Muthalagammai-123)

---

⭐ If you find this project interesting, consider giving the repository a star!

*Built with Python, RAG, and Generative AI.*
