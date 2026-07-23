import os
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate

# -------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------

st.set_page_config(
    page_title="AI Resume Screening Agent",
    page_icon="🤖",
    layout="wide"
)

# -------------------------------------------------------
# OPENAI API KEY
# -------------------------------------------------------

os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]

# -------------------------------------------------------
# CUSTOM CSS
# -------------------------------------------------------

st.markdown("""
<style>

.main{
    background-color:#f7f9fc;
}

h1{
    color:#0066cc;
}

.block-container{
    padding-top:2rem;
}

.stButton>button{
    width:100%;
    background:#0066cc;
    color:white;
    border-radius:10px;
    height:55px;
    font-size:18px;
    font-weight:bold;
}

.stButton>button:hover{
    background:#0052a3;
    color:white;
}

.stTextArea textarea{
    border-radius:10px;
}

.stFileUploader{
    border:2px dashed #0066cc;
    border-radius:10px;
    padding:15px;
}

.metric-box{
    padding:10px;
    border-radius:10px;
    background:white;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------

with st.sidebar:

    st.title("⚙ Settings")

    top_k = st.slider(
        "Top Candidates",
        1,
        10,
        5
    )

    temperature = st.slider(
        "AI Creativity",
        0.0,
        1.0,
        0.0,
        0.1
    )

    st.markdown("---")

    show_preview = st.checkbox(
        "Show Resume Preview",
        True
    )

    show_skills = st.checkbox(
        "Show Skill Match",
        True
    )

    show_missing = st.checkbox(
        "Show Missing Skills",
        True
    )

    st.markdown("---")

    st.info(
        """
AI Resume Screening

Powered by

• LangChain

• OpenAI

• FAISS

• Streamlit
"""
    )

# -------------------------------------------------------
# HEADER
# -------------------------------------------------------

st.title("🤖 AI Resume Screening Assistant")

st.write(
"""
Automatically screen resumes using **Generative AI**, compare them against the
Job Description, rank candidates, and generate HR recommendations.
"""
)

st.markdown("---")

# -------------------------------------------------------
# DASHBOARD METRICS
# -------------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

metric_uploaded = col1.empty()
metric_pages = col2.empty()
metric_shortlisted = col3.empty()
metric_processed = col4.empty()

metric_uploaded.metric(
    "Uploaded PDFs",
    0
)

metric_pages.metric(
    "Resume Pages",
    0
)

metric_shortlisted.metric(
    "Shortlisted",
    0
)

metric_processed.metric(
    "Processed",
    0
)

st.markdown("---")

# -------------------------------------------------------
# TABS
# -------------------------------------------------------

tab1, tab2 = st.tabs([
    "📂 Resume Screening",
    "📈 Dashboard"
])

# -------------------------------------------------------
# TAB 1
# -------------------------------------------------------

with tab1:

    uploaded_files = st.file_uploader(
        "Upload Resume PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    job_description = st.text_area(
        "Paste Job Description",
        height=220,
        placeholder="""
Example:

Looking for a Data Scientist with

• Python

• SQL

• Machine Learning

• Deep Learning

• NLP

• LangChain

• Streamlit

• Communication Skills
"""
    )

    run_button = st.button(
        "🚀 Analyze Resumes"
    )

# -------------------------------------------------------
# TAB 2
# -------------------------------------------------------

with tab2:

    st.subheader("📊 Dashboard")

    st.write(
"""
After screening resumes, this dashboard will display:

• Candidate Ranking

• Average ATS Score

• Number of Shortlisted Candidates

• Resume Statistics

• Downloadable HR Report
"""
    )

# -------------------------------------------------------
# MAIN SCREENING LOGIC
# -------------------------------------------------------

if run_button:

    if not uploaded_files:

        st.warning("Please upload resume PDFs.")

        st.stop()

    if not job_description.strip():

        st.warning("Please paste the Job Description.")

        st.stop()

    documents = []

    progress = st.progress(0)

    status = st.empty()

    for index, file in enumerate(uploaded_files):

        status.info(f"Loading {file.name}")

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:

            tmp.write(file.read())

            temp_path = tmp.name

        loader = PyPDFLoader(temp_path)

        docs = loader.load()

        for doc in docs:

            doc.metadata["candidate"] = file.name

        documents.extend(docs)

        os.remove(temp_path)

        progress.progress(
            (index + 1) / len(uploaded_files)
        )

    progress.empty()

    status.success("All resumes loaded successfully.")

    metric_uploaded.metric(
        "Uploaded PDFs",
        len(uploaded_files)
    )

    metric_pages.metric(
        "Resume Pages",
        len(documents)
    )

    with st.spinner("Creating Vector Database..."):

        embeddings = OpenAIEmbeddings()

        vectorstore = FAISS.from_documents(
            documents,
            embeddings
        )

    st.success("Vector database created successfully.")

    st.info(
        "✅ Part 1 completed successfully.\n\n"
        "Next, we'll retrieve the best resumes, evaluate them with GPT, "
        "calculate ATS scores, rank candidates, and generate downloadable reports."
    )
