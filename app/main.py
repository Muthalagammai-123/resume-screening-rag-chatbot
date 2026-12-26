# main.py

# Ensure .env is loaded before anything else
from dotenv import load_dotenv
load_dotenv()

import os
import httpx
from huggingface_hub.utils._http import set_client_factory

# Work around SSL certificate issues when downloading models from Hugging Face Hub
set_client_factory(lambda: httpx.Client(follow_redirects=True, timeout=None, verify=False))

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from groq import APIConnectionError, AuthenticationError
import tempfile
import base64
from io import BytesIO

# --- UI/UX Enhancements ---
st.set_page_config(page_title="Resume RAG Chatbot", page_icon="🤖", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for stunning modern look
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Force everything to black background */
    .stApp {
        background-color: #000000 !important;
        background: #000000 !important;
    }
    
    header, .stApp > header {
        background-color: #000000 !important;
        background: #000000 !important;
    }
    
    [data-testid="stHeader"] {
        background-color: #000000 !important;
        background: #000000 !important;
    }
    
    .main {
        background: #000000 !important;
    }
    
    .block-container {
        padding: 2rem 3rem !important;
        background: #000000 !important;
        border-radius: 20px;
        margin: 2rem auto;
    }
    
    /* Force sidebar black background on all layers */
    section[data-testid="stSidebar"] {
        background-color: #000000 !important;
    }
    
    section[data-testid="stSidebar"] > div {
        background-color: #000000 !important;
    }
    
    section[data-testid="stSidebar"] > div:first-child {
        background-color: #000000 !important;
    }
    
    .css-1d391kg, .css-6qob1r {
        background-color: #000000 !important;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #0066ff 0%, #0044cc 100%);
        color: white;
        border-radius: 12px;
        padding: 0.75em 2em;
        font-weight: 600;
        border: none;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 102, 255, 0.4);
        font-size: 1.1em;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px) scale(1.05);
        box-shadow: 0 6px 20px rgba(0, 102, 255, 0.8);
        background: linear-gradient(135deg, #0044cc 0%, #0066ff 100%);
    }
    
    .stTextInput>div>div>input {
        border-radius: 12px;
        border: 2px solid #0066ff;
        padding: 0.75em 1em;
        font-size: 1.05em;
        transition: all 0.3s ease;
        background: #0a0a0a;
        color: #0099ff;
    }
    
    .stTextInput>div>div>input:focus {
        border-color: #0099ff;
        box-shadow: 0 0 0 3px rgba(0, 102, 255, 0.3);
        background: #000000;
    }
    
    .stFileUploader>div>div {
        border-radius: 16px;
        border: 3px dashed #0066ff;
        background: #0a0a0a;
        padding: 2em;
        transition: all 0.3s ease;
    }
    
    .stFileUploader>div>div:hover {
        border-color: #0099ff;
        background: #000000;
        transform: scale(1.02);
        box-shadow: 0 0 20px rgba(0, 102, 255, 0.5);
    }
    
    .stMarkdown h1 {
        color: #0099ff;
        font-weight: 700;
        font-size: 2.5em;
        margin-bottom: 0.5em;
        text-shadow: 0 0 10px rgba(0, 153, 255, 0.5);
    }
    
    .stMarkdown h2 {
        color: #0099ff;
        font-weight: 700;
        margin-top: 1.5em;
    }
    
    .stMarkdown h3 {
        color: #0099ff;
        font-weight: 600;
    }
    
    .stMarkdown p {
        color: #66b3ff;
    }
    
    /* Comprehensive sidebar styling - all elements black background */
    div[data-testid="stSidebar"],
    section[data-testid="stSidebar"],
    [data-testid="stSidebar"],
    .css-1d391kg {
        background-color: #000000 !important;
        background: #000000 !important;
    }
    
    div[data-testid="stSidebar"] {
        background: #000000 !important;
        padding: 2rem 1rem;
        border-right: 2px solid #0066ff;
    }
    
    div[data-testid="stSidebar"] > div {
        background: #000000 !important;
    }
    
    div[data-testid="stSidebar"] > div > div {
        background: #000000 !important;
    }
    
    div[data-testid="stSidebar"] * {
        background-color: transparent !important;
    }
    
    div[data-testid="stSidebar"] .stMarkdown {
        color: #66b3ff !important;
    }
    
    div[data-testid="stSidebar"] h1, 
    div[data-testid="stSidebar"] h2, 
    div[data-testid="stSidebar"] h3 {
        color: #0099ff !important;
    }
    
    div[data-testid="stSidebar"] p {
        color: #66b3ff !important;
    }
    
    div[data-testid="stSidebar"] span {
        color: #66b3ff !important;
    }
    
    div[data-testid="stSidebar"] li {
        color: #66b3ff !important;
    }
    
    [data-testid="stSidebarNav"] {
        background: #000000 !important;
    }
    
    .stAlert {
        border-radius: 12px;
        border-left: 4px solid #0099ff;
        background: #0a0a0a;
        color: #66b3ff;
    }
    
    .stSuccess {
        background: #0a0a0a;
        border: 2px solid #0099ff;
        border-radius: 12px;
        padding: 1em;
        animation: slideIn 0.5s ease;
        color: #66b3ff;
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(-10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes bounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-10px); }
    }
    
    @keyframes rotate {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.1); }
    }
    
    .stSpinner > div {
        border-top-color: #0099ff !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Sidebar for branding and info
with st.sidebar:
    st.markdown("""
        <div style='text-align: center; padding: 1rem 0;'>
            <div style='font-size: 4em; margin-bottom: 0.5em; animation: rotate 4s linear infinite, pulse 2s ease-in-out infinite;'>🤖</div>
            <h1 style='color: #0099ff; margin: 0; font-size: 1.8em; text-shadow: 0 0 10px rgba(0, 153, 255, 0.5);'>Resume RAG</h1>
            <p style='color: #66b3ff; font-size: 0.9em; margin-top: 0.5em;'>Powered by AI</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    <div style='color: #66b3ff; padding: 0 0.5rem;'>
        <h3 style='color: #0099ff; font-size: 1.2em; margin-bottom: 1em;'>✨ Features</h3>
        <ul style='list-style: none; padding: 0;'>
            <li style='margin-bottom: 0.8em; display: flex; align-items: center;'>
                <span style='margin-right: 0.5em; animation: bounce 2s ease-in-out infinite;'>🚀</span>
                <span style='color: #66b3ff;'>Fast semantic search</span>
            </li>
            <li style='margin-bottom: 0.8em; display: flex; align-items: center;'>
                <span style='margin-right: 0.5em; animation: pulse 2s ease-in-out infinite;'>🧠</span>
                <span style='color: #66b3ff;'>Llama 3.3 70B model</span>
            </li>
            <li style='margin-bottom: 0.8em; display: flex; align-items: center;'>
                <span style='margin-right: 0.5em; animation: bounce 2s ease-in-out infinite 0.5s;'>🔒</span>
                <span style='color: #66b3ff;'>Secure & private</span>
            </li>
            <li style='margin-bottom: 0.8em; display: flex; align-items: center;'>
                <span style='margin-right: 0.5em; animation: pulse 2s ease-in-out infinite 1s;'>💡</span>
                <span style='color: #66b3ff;'>Accurate answers</span>
            </li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    <div style='text-align: center; padding: 1rem; background: rgba(0, 102, 255, 0.2); 
                border-radius: 10px; margin-top: 2em; border: 1px solid #0066ff;'>
        <p style='color: #66b3ff; margin: 0; font-size: 0.85em;'>
            💼 Upload your resume and ask anything!
        </p>
    </div>
    """, unsafe_allow_html=True)

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@st.cache_resource
def get_groq_http_client():
    return httpx.Client(verify=False)


def get_llm(temperature=0.3):
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=temperature,
        api_key=os.getenv("GROQ_API_KEY"),
        http_client=get_groq_http_client(),
    )


def invoke_llm(llm, prompt):
    try:
        return llm.invoke(prompt)
    except AuthenticationError:
        st.error(
            "Your Groq API key is invalid or expired. "
            "Create a new key at https://console.groq.com/keys, "
            "set it as `GROQ_API_KEY` in `rag-resume-chatbot/.env`, then refresh this page."
        )
        st.stop()
    except APIConnectionError:
        st.error("Could not connect to Groq. Check your internet connection and try again.")
        st.stop()


# Function to generate template preview HTML
def generate_template_preview(resume_data, template_type):
    """Generate HTML preview of resume in specified template style"""
    
    if template_type == "chronological":
        return f"""
        <div style='width: 600px; height: 800px; background: white; padding: 40px; font-family: Arial; color: #333; border: 1px solid #ddd; overflow: auto;'>
            <div style='text-align: center; border-bottom: 3px solid #333; padding-bottom: 20px; margin-bottom: 20px;'>
                <h1 style='margin: 0; font-size: 28px; color: #000;'>{resume_data.get('name', 'YOUR NAME')}</h1>
                <p style='margin: 5px 0; color: #666;'>{resume_data.get('contact', 'Email | Phone | LinkedIn')}</p>
            </div>
            <div style='margin: 20px 0;'>
                <h3 style='color: #000; border-bottom: 2px solid #333; padding-bottom: 5px;'>WORK EXPERIENCE</h3>
                <div style='margin: 15px 0;'><strong>Job Title</strong> - Company Name<br/><em>2020-Present</em><br/>• Key achievement 1<br/>• Key achievement 2</div>
            </div>
            <div style='margin: 20px 0;'>
                <h3 style='color: #000; border-bottom: 2px solid #333; padding-bottom: 5px;'>EDUCATION</h3>
                <div style='margin: 15px 0;'><strong>Degree</strong> - University<br/><em>Year</em></div>
            </div>
            <div style='margin: 20px 0;'>
                <h3 style='color: #000; border-bottom: 2px solid #333; padding-bottom: 5px;'>SKILLS</h3>
                <p>{resume_data.get('skills', 'Skill 1 • Skill 2 • Skill 3')}</p>
            </div>
        </div>
        """
    elif template_type == "modern":
        return f"""
        <div style='width: 600px; height: 800px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 0; font-family: Arial; color: white; border: 1px solid #ddd; overflow: auto;'>
            <div style='background: rgba(255,255,255,0.95); color: #333; padding: 30px; margin: 20px;'>
                <h1 style='margin: 0; font-size: 32px; color: #667eea;'>{resume_data.get('name', 'YOUR NAME')}</h1>
                <p style='margin: 10px 0; color: #666; font-size: 14px;'>{resume_data.get('contact', 'Email | Phone | LinkedIn')}</p>
            </div>
            <div style='padding: 20px; color: white;'>
                <h3 style='background: rgba(255,255,255,0.2); padding: 10px; border-radius: 5px;'>💼 EXPERIENCE</h3>
                <div style='margin: 15px 0; padding-left: 10px;'>
                    <strong>Job Title</strong> @ Company<br/>
                    <em>2020-Present</em><br/>
                    ✓ Achievement 1<br/>✓ Achievement 2
                </div>
            </div>
            <div style='padding: 20px; color: white;'>
                <h3 style='background: rgba(255,255,255,0.2); padding: 10px; border-radius: 5px;'>🎓 EDUCATION</h3>
                <div style='margin: 15px 0; padding-left: 10px;'>
                    <strong>Degree</strong><br/>University - Year
                </div>
            </div>
            <div style='padding: 20px; color: white;'>
                <h3 style='background: rgba(255,255,255,0.2); padding: 10px; border-radius: 5px;'>⚡ SKILLS</h3>
                <p style='padding-left: 10px;'>{resume_data.get('skills', 'Skill 1 | Skill 2 | Skill 3')}</p>
            </div>
        </div>
        """
    elif template_type == "functional":
        return f"""
        <div style='width: 600px; height: 800px; background: white; padding: 40px; font-family: Arial; color: #333; border: 1px solid #ddd; overflow: auto;'>
            <div style='background: #f0f0f0; padding: 20px; margin: -40px -40px 20px -40px;'>
                <h1 style='margin: 0; font-size: 28px; color: #000;'>{resume_data.get('name', 'YOUR NAME')}</h1>
                <p style='margin: 5px 0; color: #666;'>{resume_data.get('contact', 'Email | Phone | LinkedIn')}</p>
            </div>
            <div style='margin: 20px 0;'>
                <h3 style='color: #0066cc; text-transform: uppercase;'>Core Competencies</h3>
                <ul style='columns: 2; column-gap: 20px;'>
                    <li>Leadership & Management</li>
                    <li>Strategic Planning</li>
                    <li>Team Building</li>
                    <li>Project Management</li>
                </ul>
            </div>
            <div style='margin: 20px 0;'>
                <h3 style='color: #0066cc; text-transform: uppercase;'>Professional Skills</h3>
                <div style='margin: 10px 0;'>
                    <strong>Technical Skills</strong><br/>
                    • Proficiency in key technologies<br/>
                    • System architecture design
                </div>
            </div>
            <div style='margin: 20px 0;'>
                <h3 style='color: #0066cc; text-transform: uppercase;'>Work History</h3>
                <p><strong>Company Name</strong> (2020-Present)</p>
            </div>
        </div>
        """
    elif template_type == "ats":
        return f"""
        <div style='width: 600px; height: 800px; background: white; padding: 40px; font-family: "Times New Roman", serif; color: #000; border: 1px solid #ddd; overflow: auto;'>
            <div style='text-align: center; margin-bottom: 20px;'>
                <h1 style='margin: 0; font-size: 24px; font-weight: bold;'>{resume_data.get('name', 'YOUR NAME')}</h1>
                <p style='margin: 5px 0; font-size: 12px;'>{resume_data.get('contact', 'Email | Phone | LinkedIn')}</p>
            </div>
            <div style='margin: 20px 0;'>
                <h3 style='font-size: 16px; font-weight: bold; text-transform: uppercase; border-bottom: 1px solid #000;'>PROFESSIONAL SUMMARY</h3>
                <p style='font-size: 12px; line-height: 1.6;'>Results-driven professional with expertise in [key skills]. Proven track record of delivering results.</p>
            </div>
            <div style='margin: 20px 0;'>
                <h3 style='font-size: 16px; font-weight: bold; text-transform: uppercase; border-bottom: 1px solid #000;'>WORK EXPERIENCE</h3>
                <p style='font-size: 12px;'><strong>Job Title</strong> | Company Name | 2020-Present</p>
                <ul style='font-size: 12px;'>
                    <li>Key accomplishment with metrics</li>
                    <li>Achievement demonstrating impact</li>
                </ul>
            </div>
            <div style='margin: 20px 0;'>
                <h3 style='font-size: 16px; font-weight: bold; text-transform: uppercase; border-bottom: 1px solid #000;'>SKILLS</h3>
                <p style='font-size: 12px;'>{resume_data.get('skills', 'Python, JavaScript, SQL, AWS, Docker, Git')}</p>
            </div>
            <div style='margin: 20px 0;'>
                <h3 style='font-size: 16px; font-weight: bold; text-transform: uppercase; border-bottom: 1px solid #000;'>EDUCATION</h3>
                <p style='font-size: 12px;'><strong>Degree</strong> | University | Year</p>
            </div>
        </div>
        """
    else:  # executive
        return f"""
        <div style='width: 600px; height: 800px; background: #1a1a1a; padding: 0; font-family: Georgia, serif; color: white; border: 1px solid #ddd; overflow: auto;'>
            <div style='background: linear-gradient(135deg, #2d3436 0%, #000000 100%); padding: 40px; border-left: 5px solid #gold;'>
                <h1 style='margin: 0; font-size: 32px; color: #d4af37; font-weight: bold;'>{resume_data.get('name', 'YOUR NAME')}</h1>
                <p style='margin: 10px 0; color: #ccc; font-size: 16px; font-style: italic;'>Senior Executive | Industry Leader</p>
                <p style='margin: 10px 0; color: #aaa; font-size: 14px;'>{resume_data.get('contact', 'Email | Phone | LinkedIn')}</p>
            </div>
            <div style='padding: 30px; background: #1a1a1a;'>
                <h3 style='color: #d4af37; font-size: 20px; border-bottom: 2px solid #d4af37; padding-bottom: 10px;'>EXECUTIVE PROFILE</h3>
                <p style='font-size: 14px; line-height: 1.8; color: #ddd;'>Strategic leader with 15+ years driving organizational growth and transformation.</p>
                
                <h3 style='color: #d4af37; font-size: 20px; border-bottom: 2px solid #d4af37; padding-bottom: 10px; margin-top: 25px;'>KEY ACHIEVEMENTS</h3>
                <ul style='font-size: 14px; line-height: 1.8; color: #ddd;'>
                    <li>Increased revenue by 150% through strategic initiatives</li>
                    <li>Led digital transformation affecting 1000+ employees</li>
                </ul>
                
                <h3 style='color: #d4af37; font-size: 20px; border-bottom: 2px solid #d4af37; padding-bottom: 10px; margin-top: 25px;'>EXPERIENCE</h3>
                <p style='font-size: 14px; color: #ddd;'><strong style='color: #d4af37;'>Chief Executive Officer</strong><br/>Company Name | 2018-Present</p>
            </div>
        </div>
        """


# Main content area
st.markdown("""
    <div style='text-align: center; margin-bottom: 2em;'>
        <h1 style='color: #0099ff;'><span style='animation: rotate 3s linear infinite;'>🎯</span> Resume RAG Chatbot</h1>
        <p style='font-size: 1.2em; color: #66b3ff; margin-top: 1em;'>
            Upload resumes and get AI-powered insights or shortlist candidates
        </p>
    </div>
""", unsafe_allow_html=True)

# Add mode selection
mode = st.radio(
    "**Choose Mode:**",
    ["Single Resume Q&A", "Multiple Resume Shortlisting", "Resume Template Advisor", "Mock Interview Prep"],
    horizontal=True,
    label_visibility="visible"
)

if mode == "Single Resume Q&A":
    st.markdown("""
        <div style='margin: 1em 0;'>
            <h3 style='color: #0099ff;'>📄 Single Resume Mode</h3>
            <p style='color: #66b3ff;'>Upload one resume and ask questions about it</p>
        </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("**Upload resume (PDF)**", type=["pdf"], key="single")

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name

        with st.spinner("Processing your PDF and building knowledge base..."):
            loader = PyPDFLoader(tmp_file_path)
            documents = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            docs = text_splitter.split_documents(documents)
            embeddings = get_embeddings()
            faiss_index = FAISS.from_documents(docs, embeddings)

        st.success("✅ Resume processed! You can now ask questions.")
        st.markdown("---")
        st.markdown("""
            <div style='margin: 2em 0 1em 0;'>
                <h3 style='color: #0099ff; font-size: 1.5em;'>💬 Ask a question about the resume</h3>
                <p style='color: #66b3ff; font-size: 0.95em;'>Try: "What are the key skills?" or "Summarize experience"</p>
            </div>
        """, unsafe_allow_html=True)
        query = st.text_input("Your Question", placeholder="e.g. What Python projects are mentioned?", key="query_input")
        if query:
            with st.spinner("🔍 Searching and generating answer..."):
                retriever = faiss_index.as_retriever()
                relevant_docs = retriever.invoke(query)
                st.markdown("#### 📚 Relevant Context Found:")
                for i, doc in enumerate(relevant_docs, 1):
                    st.markdown(f"""
                        <div style='background: #0a0a0a;
                                    border: 2px solid #0066ff;
                                    border-radius: 10px;
                                    padding: 1em;
                                    margin-bottom: 1em;
                                    box-shadow: 0 0 15px rgba(0, 102, 255, 0.3);'>
                            <strong style='color: #0099ff;'>Context {i}:</strong><br/>
                            <span style='color: #66b3ff;'>{doc.page_content}</span>
                        </div>
                    """, unsafe_allow_html=True)

                # Use Groq (fast, free, high-quality)
                llm = get_llm(temperature=0.3)
                context = "\n\n".join([doc.page_content for doc in relevant_docs])
                prompt = f"""Based on the following context from a resume, answer the question concisely and accurately.

Context:
{context}

Question: {query}

Answer:"""
                st.markdown("#### 🤖 AI Response:")
                response = invoke_llm(llm, prompt)
                st.markdown(f"""
                    <div style='background: linear-gradient(135deg, #0066ff 0%, #0044cc 100%);
                                border-radius: 15px;
                                padding: 1.5em;
                                margin-top: 1em;
                                box-shadow: 0 0 30px rgba(0, 102, 255, 0.6);'>
                        <div style='color: white !important; 
                                  font-size: 1.15em; 
                                  line-height: 1.6; 
                                  margin: 0;'>
                            {response.content.replace('<', '&lt;').replace('>', '&gt;')}
                        </div>
                    </div>
                """, unsafe_allow_html=True)

elif mode == "Multiple Resume Shortlisting":  # Multiple Resume Shortlisting Mode
    st.markdown("""
        <div style='margin: 1em 0;'>
            <h3 style='color: #0099ff;'>📚 Multiple Resume Shortlisting</h3>
            <p style='color: #66b3ff;'>Upload multiple resumes and define requirements for shortlisting</p>
        </div>
    """, unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader(
        "**Upload multiple resumes (PDF)**", 
        type=["pdf"], 
        accept_multiple_files=True,
        key="multiple"
    )
    
    requirements = st.text_area(
        "**Company Requirements**",
        placeholder="e.g., Python, AWS, 5+ years experience, machine learning, cloud computing...",
        height=100,
        help="Enter the job requirements, skills, experience needed"
    )
    
    if uploaded_files and requirements:
        if st.button("🔍 Shortlist Resumes", type="primary"):
            with st.spinner("Processing all resumes and analyzing..."):
                # Process all resumes
                resume_data = []
                embeddings_model = get_embeddings()
                
                for uploaded_file in uploaded_files:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        tmp_file_path = tmp_file.name
                    
                    loader = PyPDFLoader(tmp_file_path)
                    documents = loader.load()
                    full_text = "\n".join([doc.page_content for doc in documents])
                    
                    resume_data.append({
                        "name": uploaded_file.name,
                        "content": full_text,
                        "documents": documents
                    })
                
                # Use LLM to evaluate each resume
                llm = get_llm(temperature=0.3)
                
                shortlisted = []
                rejected = []
                
                for resume in resume_data:
                    evaluation_prompt = f"""Evaluate this resume against the job requirements and provide a detailed analysis.

Job Requirements:
{requirements}

Resume Content:
{resume['content'][:4000]}

Provide your evaluation in this exact format:
DECISION: [SELECTED or REJECTED]
MATCH_SCORE: [0-100]
REASONS:
- [reason 1]
- [reason 2]
- [reason 3]

Be specific about skills, experience, and qualifications."""

                    response = invoke_llm(llm, evaluation_prompt)
                    evaluation = response.content
                    
                    # Parse response
                    decision = "REJECTED"
                    if "DECISION: SELECTED" in evaluation or "DECISION:SELECTED" in evaluation:
                        decision = "SELECTED"
                    
                    # Extract match score
                    match_score = "N/A"
                    if "MATCH_SCORE:" in evaluation:
                        try:
                            score_line = [line for line in evaluation.split('\n') if 'MATCH_SCORE:' in line][0]
                            match_score = score_line.split(':')[1].strip()
                        except:
                            match_score = "N/A"
                    
                    resume_eval = {
                        "name": resume["name"],
                        "decision": decision,
                        "match_score": match_score,
                        "evaluation": evaluation
                    }
                    
                    if decision == "SELECTED":
                        shortlisted.append(resume_eval)
                    else:
                        rejected.append(resume_eval)
                
                # Display results
                st.markdown("---")
                st.markdown(f"""
                    <div style='text-align: center; margin: 2em 0;'>
                        <h2 style='color: #0099ff;'>📊 Shortlisting Results</h2>
                        <p style='color: #66b3ff; font-size: 1.1em;'>
                            ✅ Selected: {len(shortlisted)} | ❌ Rejected: {len(rejected)} | 📄 Total: {len(uploaded_files)}
                        </p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Show shortlisted resumes
                if shortlisted:
                    st.markdown("""
                        <h3 style='color: #00ff00; margin-top: 2em;'>✅ Shortlisted Candidates</h3>
                    """, unsafe_allow_html=True)
                    
                    for idx, resume in enumerate(shortlisted, 1):
                        st.markdown(f"""
                            <div style='background: linear-gradient(135deg, #003300 0%, #006600 100%);
                                        border: 2px solid #00ff00;
                                        border-radius: 15px;
                                        padding: 1.5em;
                                        margin-bottom: 1.5em;
                                        box-shadow: 0 0 20px rgba(0, 255, 0, 0.3);'>
                                <h4 style='color: #00ff00; margin: 0 0 0.5em 0;'>
                                    {idx}. {resume['name']} - Match Score: {resume['match_score']}
                                </h4>
                                <div style='color: #99ff99; white-space: pre-wrap; line-height: 1.6;'>
                                    {resume['evaluation'].replace('<', '&lt;').replace('>', '&gt;')}
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                
                # Show rejected resumes
                if rejected:
                    st.markdown("""
                        <h3 style='color: #ff6666; margin-top: 2em;'>❌ Not Selected</h3>
                    """, unsafe_allow_html=True)
                    
                    for idx, resume in enumerate(rejected, 1):
                        st.markdown(f"""
                            <div style='background: linear-gradient(135deg, #330000 0%, #660000 100%);
                                        border: 2px solid #ff6666;
                                        border-radius: 15px;
                                        padding: 1.5em;
                                        margin-bottom: 1.5em;
                                        box-shadow: 0 0 20px rgba(255, 0, 0, 0.3);'>
                                <h4 style='color: #ff6666; margin: 0 0 0.5em 0;'>
                                    {idx}. {resume['name']} - Match Score: {resume['match_score']}
                                </h4>
                                <div style='color: #ff9999; white-space: pre-wrap; line-height: 1.6;'>
                                    {resume['evaluation'].replace('<', '&lt;').replace('>', '&gt;')}
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
    
    elif not uploaded_files:
        st.markdown("""
            <div style='text-align: center; 
                        padding: 3em 2em; 
                        background: #0a0a0a;
                        border: 2px solid #0066ff;
                        border-radius: 15px;
                        margin-top: 2em;
                        box-shadow: 0 0 30px rgba(0, 102, 255, 0.3);'>
                <div style='font-size: 4em; margin-bottom: 0.5em; animation: bounce 2s ease-in-out infinite;'>📚</div>
                <h3 style='color: #0099ff; margin-bottom: 0.5em;'>No Resumes Uploaded Yet</h3>
                <p style='color: #66b3ff; font-size: 1.05em;'>
                    Upload multiple PDF resumes to start the shortlisting process!
                </p>
            </div>
        """, unsafe_allow_html=True)

elif mode == "Resume Template Advisor":
    st.markdown("""
        <div style='margin: 1em 0;'>
            <h3 style='color: #0099ff;'>📋 Resume Template Advisor</h3>
            <p style='color: #66b3ff;'>Upload your resume and get AI-powered template recommendations</p>
        </div>
    """, unsafe_allow_html=True)
    
    uploaded_template_file = st.file_uploader(
        "**Upload your resume (PDF)**", 
        type=["pdf"], 
        key="template_advisor"
    )
    
    if uploaded_template_file:
        if st.button("🎨 Analyze & Suggest Templates", type="primary"):
            with st.spinner("Analyzing your resume and generating template recommendations..."):
                # Process the resume
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_template_file.read())
                    tmp_file_path = tmp_file.name
                
                loader = PyPDFLoader(tmp_file_path)
                documents = loader.load()
                full_text = "\n".join([doc.page_content for doc in documents])
                
                # Use LLM to analyze resume and suggest templates
                llm = get_llm(temperature=0.7)
                
                template_prompt = f"""Analyze this resume and provide comprehensive template recommendations.

Resume Content:
{full_text[:5000]}

Provide a detailed analysis with the following structure:

1. CURRENT RESUME ANALYSIS:
- Current format/style used
- Strengths of current format
- Weaknesses of current format

2. RECOMMENDED TEMPLATES (suggest 4-5 different templates):
For each template provide:
- Template Name
- Best For: (who should use this)
- Key Features
- Pros and Cons
- Match Score for this resume (0-100)

Template options to consider:
- Chronological Resume (Traditional, date-focused)
- Functional/Skills-Based Resume (Emphasizes skills over timeline)
- Combination/Hybrid Resume (Mix of chronological and functional)
- Modern/Creative Resume (Visual design, graphics)
- ATS-Friendly Resume (Optimized for applicant tracking systems)
- Academic CV (For academic positions)
- Executive Resume (For senior-level positions)

3. TOP RECOMMENDATION:
- Which template is BEST for this specific resume and why
- Specific improvements to make
- Industry considerations

Be specific and detailed in your recommendations."""

                response = invoke_llm(llm, template_prompt)
                analysis = response.content
                
                # Display results
                st.markdown("---")
                st.markdown("""
                    <div style='text-align: center; margin: 2em 0;'>
                        <h2 style='color: #0099ff;'>🎨 Template Analysis & Recommendations</h2>
                    </div>
                """, unsafe_allow_html=True)
                
                # Parse and display the analysis
                sections = analysis.split('\n\n')
                
                for section in sections:
                    if section.strip():
                        # Check if it's a major section header
                        if any(keyword in section.upper() for keyword in ['CURRENT RESUME', 'RECOMMENDED TEMPLATES', 'TOP RECOMMENDATION']):
                            st.markdown(f"""
                                <div style='background: linear-gradient(135deg, #0066ff 0%, #0044cc 100%);
                                            border-radius: 15px;
                                            padding: 1.5em;
                                            margin: 1.5em 0;
                                            box-shadow: 0 0 30px rgba(0, 102, 255, 0.6);'>
                                    <div style='color: white !important; 
                                              font-size: 1.1em; 
                                              line-height: 1.8; 
                                              white-space: pre-wrap;'>
                                        {section.replace('<', '&lt;').replace('>', '&gt;')}
                                    </div>
                                </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                                <div style='background: #0a0a0a;
                                            border: 2px solid #0066ff;
                                            border-radius: 12px;
                                            padding: 1.2em;
                                            margin: 1em 0;
                                            box-shadow: 0 0 15px rgba(0, 102, 255, 0.3);'>
                                    <div style='color: #66b3ff; 
                                              line-height: 1.7; 
                                              white-space: pre-wrap;'>
                                        {section.replace('<', '&lt;').replace('>', '&gt;')}
                                    </div>
                                </div>
                            """, unsafe_allow_html=True)
                
                # Extract resume info using LLM
                st.markdown("---")
                st.markdown("""
                    <h3 style='color: #0099ff; margin-top: 2em;'>🎨 Visual Template Previews</h3>
                    <p style='color: #66b3ff;'>See how your resume would look in different template styles</p>
                """, unsafe_allow_html=True)
                
                extract_prompt = f"""Extract key information from this resume:

{full_text[:3000]}

Provide ONLY in this exact format:
NAME: [Full Name]
CONTACT: [Email | Phone | LinkedIn]
SKILLS: [Key skills separated by commas]"""

                extract_response = invoke_llm(llm, extract_prompt)
                resume_info = {}
                for line in extract_response.content.split('\n'):
                    if ':' in line:
                        key, value = line.split(':', 1)
                        resume_info[key.strip().lower()] = value.strip()
                
                # Display template previews
                template_options = [
                    ("Chronological", "chronological", "Traditional format with timeline focus"),
                    ("Modern/Creative", "modern", "Visual design with colors and graphics"),
                    ("Functional", "functional", "Skills-focused layout"),
                    ("ATS-Friendly", "ats", "Optimized for applicant tracking systems"),
                    ("Executive", "executive", "Premium format for senior roles")
                ]
                
                cols = st.columns(2)
                for idx, (name, template_type, desc) in enumerate(template_options):
                    with cols[idx % 2]:
                        st.markdown(f"""
                            <div style='margin-bottom: 2em;'>
                                <h4 style='color: #0099ff;'>{name} Template</h4>
                                <p style='color: #66b3ff; font-size: 0.9em; margin-bottom: 10px;'>{desc}</p>
                            </div>
                        """, unsafe_allow_html=True)
                        
                        preview_html = generate_template_preview(resume_info, template_type)
                        st.components.v1.html(preview_html, height=400, scrolling=True)
                        
                        st.markdown(f"""
                            <div style='text-align: center; margin-top: 10px;'>
                                <p style='color: #66b3ff; font-size: 0.85em;'>
                                    ✨ This is a preview showing the {name.lower()} template style
                                </p>
                            </div>
                        """, unsafe_allow_html=True)
                
                # Add template examples section
                st.markdown("---")
                st.markdown("""
                    <h3 style='color: #0099ff; margin-top: 2em;'>📚 Template Details & Best Practices</h3>
                """, unsafe_allow_html=True)
                
                templates_info = {
                    "📅 Chronological Resume": {
                        "description": "Lists work experience in reverse chronological order",
                        "best_for": "Steady career progression, no employment gaps",
                        "color": "#0066ff"
                    },
                    "🎯 Functional Resume": {
                        "description": "Focuses on skills and abilities rather than work history",
                        "best_for": "Career changers, employment gaps, diverse experience",
                        "color": "#00aaff"
                    },
                    "🔄 Combination Resume": {
                        "description": "Combines skills section with chronological work history",
                        "best_for": "Highlighting specific skills while showing experience",
                        "color": "#0088ff"
                    },
                    "🎨 Modern/Creative Resume": {
                        "description": "Uses visual elements, colors, and graphics",
                        "best_for": "Creative fields, design, marketing, startups",
                        "color": "#00ccff"
                    },
                    "🤖 ATS-Friendly Resume": {
                        "description": "Optimized for Applicant Tracking Systems with keywords",
                        "best_for": "Corporate jobs, large companies, online applications",
                        "color": "#0077ff"
                    },
                    "🎓 Academic CV": {
                        "description": "Comprehensive document with publications, research, teaching",
                        "best_for": "Academic positions, research roles, professorships",
                        "color": "#0055ff"
                    },
                    "👔 Executive Resume": {
                        "description": "Strategic achievements, leadership impact, C-suite format",
                        "best_for": "Senior-level positions, executives, directors",
                        "color": "#0099ff"
                    }
                }
                
                cols = st.columns(2)
                for idx, (template_name, info) in enumerate(templates_info.items()):
                    with cols[idx % 2]:
                        st.markdown(f"""
                            <div style='background: linear-gradient(135deg, {info['color']}22 0%, {info['color']}11 100%);
                                        border: 2px solid {info['color']};
                                        border-radius: 12px;
                                        padding: 1.2em;
                                        margin-bottom: 1em;
                                        box-shadow: 0 0 15px {info['color']}44;'>
                                <h4 style='color: {info['color']}; margin: 0 0 0.5em 0;'>{template_name}</h4>
                                <p style='color: #66b3ff; margin: 0.5em 0; font-size: 0.95em;'>
                                    <strong>Description:</strong> {info['description']}
                                </p>
                                <p style='color: #88ccff; margin: 0.5em 0; font-size: 0.9em;'>
                                    <strong>Best For:</strong> {info['best_for']}
                                </p>
                            </div>
                        """, unsafe_allow_html=True)
    
    else:
        st.markdown("""
            <div style='text-align: center; 
                        padding: 3em 2em; 
                        background: #0a0a0a;
                        border: 2px solid #0066ff;
                        border-radius: 15px;
                        margin-top: 2em;
                        box-shadow: 0 0 30px rgba(0, 102, 255, 0.3);'>
                <div style='font-size: 4em; margin-bottom: 0.5em; animation: pulse 2s ease-in-out infinite;'>📋</div>
                <h3 style='color: #0099ff; margin-bottom: 0.5em;'>Upload Resume for Template Analysis</h3>
                <p style='color: #66b3ff; font-size: 1.05em;'>
                    Get personalized template recommendations based on your experience and goals!
                </p>
            </div>
        """, unsafe_allow_html=True)

elif mode == "Mock Interview Prep":
    st.markdown("""
        <div style='margin: 1em 0;'>
            <h3 style='color: #0099ff;'>🎤 Mock Interview Preparation</h3>
            <p style='color: #66b3ff;'>Upload your resume and get personalized interview questions with model answers</p>
        </div>
    """, unsafe_allow_html=True)
    
    uploaded_interview_file = st.file_uploader(
        "**Upload your resume (PDF)**", 
        type=["pdf"], 
        key="interview_prep"
    )
    
    if uploaded_interview_file:
        # Add job role selector
        job_role = st.text_input(
            "**Target Job Role (Optional)**",
            placeholder="e.g., Software Engineer, Data Scientist, Project Manager",
            help="Specify the role you're interviewing for to get more targeted questions"
        )
        
        # Add difficulty level
        difficulty = st.select_slider(
            "**Interview Difficulty Level**",
            options=["Entry Level", "Mid Level", "Senior Level", "Executive"],
            value="Mid Level"
        )
        
        if st.button("🎯 Generate Interview Questions", type="primary"):
            with st.spinner("Analyzing your resume and generating personalized interview questions..."):
                # Process the resume
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_interview_file.read())
                    tmp_file_path = tmp_file.name
                
                loader = PyPDFLoader(tmp_file_path)
                documents = loader.load()
                full_text = "\n".join([doc.page_content for doc in documents])
                
                # Use LLM to generate interview questions
                llm = get_llm(temperature=0.7)
                
                role_context = f"for a {job_role} position" if job_role else "based on the resume content"
                
                interview_prompt = f"""Based on this resume, generate comprehensive mock interview questions {role_context} at {difficulty} level.

Resume Content:
{full_text[:5000]}

Generate 10-12 interview questions covering:
1. Technical Questions (based on skills mentioned)
2. Behavioral Questions (based on experience)
3. Situational Questions (role-specific scenarios)
4. Questions about specific projects/achievements mentioned

For EACH question provide:
- Question number and category
- The interview question
- Model Answer (what a strong candidate would say)
- Key Points to Cover (bullet points)
- Common Mistakes to Avoid

Format each question block clearly with separators."""

                response = invoke_llm(llm, interview_prompt)
                questions_content = response.content
                
                # Display results
                st.markdown("---")
                st.markdown(f"""
                    <div style='text-align: center; margin: 2em 0;'>
                        <h2 style='color: #0099ff;'>🎤 Your Personalized Interview Questions</h2>
                        <p style='color: #66b3ff; font-size: 1.1em;'>
                            Level: {difficulty} | Role: {job_role if job_role else 'General'}
                        </p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Parse and display questions
                question_blocks = questions_content.split('\n\n')
                question_num = 1
                
                for block in question_blocks:
                    if block.strip() and len(block) > 50:  # Filter out empty or very short blocks
                        # Determine category color
                        if 'Technical' in block or 'TECHNICAL' in block:
                            color = "#00ccff"
                            icon = "💻"
                            category = "Technical"
                        elif 'Behavioral' in block or 'BEHAVIORAL' in block:
                            color = "#00ff99"
                            icon = "🧠"
                            category = "Behavioral"
                        elif 'Situational' in block or 'SITUATIONAL' in block:
                            color = "#ff9900"
                            icon = "🎯"
                            category = "Situational"
                        else:
                            color = "#0099ff"
                            icon = "❓"
                            category = "General"
                        
                        # Format the block with highlighted headings
                        formatted_block = block.replace('<', '&lt;').replace('>', '&gt;')
                        
                        # Highlight specific headings
                        formatted_block = formatted_block.replace(
                            '### Question',
                            '<div style="color: #00ddff; font-size: 1.15em; font-weight: bold; margin: 1em 0 0.5em 0; border-bottom: 2px solid #00ddff; padding-bottom: 0.3em;">❓ Question</div>'
                        )
                        formatted_block = formatted_block.replace(
                            '### Model Answer',
                            '<div style="color: #00ff99; font-size: 1.15em; font-weight: bold; margin: 1.5em 0 0.5em 0; border-bottom: 2px solid #00ff99; padding-bottom: 0.3em;">✅ Model Answer</div>'
                        )
                        formatted_block = formatted_block.replace(
                            '### Key Points to Cover',
                            '<div style="color: #ffaa00; font-size: 1.15em; font-weight: bold; margin: 1.5em 0 0.5em 0; border-bottom: 2px solid #ffaa00; padding-bottom: 0.3em;">🔑 Key Points to Cover</div>'
                        )
                        formatted_block = formatted_block.replace(
                            '### Common Mistakes to Avoid',
                            '<div style="color: #ff6666; font-size: 1.15em; font-weight: bold; margin: 1.5em 0 0.5em 0; border-bottom: 2px solid #ff6666; padding-bottom: 0.3em;">⚠️ Common Mistakes to Avoid</div>'
                        )
                        
                        st.markdown(f"""
                            <div style='background: linear-gradient(135deg, {color}11 0%, {color}22 100%);
                                        border-left: 5px solid {color};
                                        border-radius: 12px;
                                        padding: 1.5em;
                                        margin: 1.5em 0;
                                        box-shadow: 0 0 20px {color}33;'>
                                <div style='color: {color}; font-size: 1.2em; font-weight: bold; margin-bottom: 0.5em;'>
                                    {icon} Question {question_num} - {category}
                                </div>
                                <div style='color: #66b3ff; 
                                          line-height: 1.8; 
                                          white-space: pre-wrap;
                                          font-size: 1.05em;'>
                                    {formatted_block}
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                        question_num += 1
                
                # Add interview tips section
                st.markdown("---")
                st.markdown("""
                    <h3 style='color: #0099ff; margin-top: 2em;'>💡 General Interview Tips</h3>
                """, unsafe_allow_html=True)
                
                tips = {
                    "🎯 STAR Method": {
                        "tip": "Use STAR (Situation, Task, Action, Result) for behavioral questions",
                        "color": "#0066ff"
                    },
                    "📊 Quantify Achievements": {
                        "tip": "Always include metrics and numbers when discussing accomplishments",
                        "color": "#00aaff"
                    },
                    "🤝 Ask Questions": {
                        "tip": "Prepare thoughtful questions about the role, team, and company",
                        "color": "#0088ff"
                    },
                    "⏰ Practice Timing": {
                        "tip": "Keep answers concise (2-3 minutes) and practice out loud",
                        "color": "#00ccff"
                    },
                    "📝 Research": {
                        "tip": "Study the company, recent news, and understand their products/services",
                        "color": "#0077ff"
                    },
                    "😊 Body Language": {
                        "tip": "Maintain eye contact, smile, and show enthusiasm throughout",
                        "color": "#0099ff"
                    }
                }
                
                cols = st.columns(2)
                for idx, (tip_title, tip_info) in enumerate(tips.items()):
                    with cols[idx % 2]:
                        st.markdown(f"""
                            <div style='background: linear-gradient(135deg, {tip_info['color']}22 0%, {tip_info['color']}11 100%);
                                        border: 2px solid {tip_info['color']};
                                        border-radius: 12px;
                                        padding: 1em;
                                        margin-bottom: 1em;
                                        box-shadow: 0 0 15px {tip_info['color']}44;'>
                                <h4 style='color: {tip_info['color']}; margin: 0 0 0.5em 0;'>{tip_title}</h4>
                                <p style='color: #66b3ff; margin: 0; font-size: 0.95em;'>
                                    {tip_info['tip']}
                                </p>
                            </div>
                        """, unsafe_allow_html=True)
                
                # Add preparation checklist
                st.markdown("---")
                st.markdown("""
                    <h3 style='color: #0099ff; margin-top: 2em;'>✅ Interview Day Checklist</h3>
                """, unsafe_allow_html=True)
                
                checklist_items = [
                    "Test your internet/video setup (for virtual interviews)",
                    "Print extra copies of your resume",
                    "Prepare a list of questions to ask the interviewer",
                    "Review the job description one more time",
                    "Dress appropriately for the company culture",
                    "Arrive 10-15 minutes early (or log in early for virtual)",
                    "Bring a notepad and pen",
                    "Turn off phone notifications"
                ]
                
                checklist_html = "<ul style='color: #66b3ff; line-height: 2; font-size: 1.05em;'>"
                for item in checklist_items:
                    checklist_html += f"<li>☑️ {item}</li>"
                checklist_html += "</ul>"
                
                st.markdown(f"""
                    <div style='background: #0a0a0a;
                                border: 2px solid #0099ff;
                                border-radius: 12px;
                                padding: 1.5em;
                                box-shadow: 0 0 20px rgba(0, 102, 255, 0.3);'>
                        {checklist_html}
                    </div>
                """, unsafe_allow_html=True)
    
    else:
        st.markdown("""
            <div style='text-align: center; 
                        padding: 3em 2em; 
                        background: #0a0a0a;
                        border: 2px solid #0066ff;
                        border-radius: 15px;
                        margin-top: 2em;
                        box-shadow: 0 0 30px rgba(0, 102, 255, 0.3);'>
                <div style='font-size: 4em; margin-bottom: 0.5em; animation: bounce 2s ease-in-out infinite;'>🎤</div>
                <h3 style='color: #0099ff; margin-bottom: 0.5em;'>Upload Resume for Interview Prep</h3>
                <p style='color: #66b3ff; font-size: 1.05em;'>
                    Get personalized interview questions based on your resume and target role!
                </p>
            </div>
        """, unsafe_allow_html=True)

if mode == "Single Resume Q&A" and uploaded_file is None:
    st.markdown("""
        <div style='text-align: center; 
                    padding: 3em 2em; 
                    background: #0a0a0a;
                    border: 2px solid #0066ff;
                    border-radius: 15px;
                    margin-top: 2em;
                    box-shadow: 0 0 30px rgba(0, 102, 255, 0.3);'>
            <div style='font-size: 4em; margin-bottom: 0.5em; animation: bounce 2s ease-in-out infinite;'>📄</div>
            <h3 style='color: #0099ff; margin-bottom: 0.5em;'>No Resume Uploaded Yet</h3>
            <p style='color: #66b3ff; font-size: 1.05em;'>
                Upload a PDF resume above to start asking questions!
            </p>
        </div>
    """, unsafe_allow_html=True)
