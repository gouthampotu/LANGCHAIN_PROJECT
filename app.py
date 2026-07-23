import os
import json
import tempfile
from datetime import datetime

import pandas as pd
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate

# =========================================================
# 🔑 OPENAI API KEY
# =========================================================
os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]

# =========================================================
# 🖥️ Page Config
# =========================================================
st.set_page_config(
    page_title="HR Resume Screening AI Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 🎨 Custom Styling
# =========================================================
st.markdown(
    """
    <style>
        .main {
            background-color: #f7f9fc;
        }
        .hero {
            padding: 2rem 2.2rem;
            border-radius: 18px;
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #ec4899 100%);
            color: white;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);
        }
        .hero h1 {
            margin: 0;
            font-size: 2.1rem;
        }
        .hero p {
            margin-top: 0.4rem;
            font-size: 1.02rem;
            opacity: 0.92;
        }
        .metric-card {
            background: white;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            box-shadow: 0 2px 10px rgba(0,0,0,0.06);
            text-align: center;
        }
        .candidate-card {
            border-radius: 16px;
            padding: 1.1rem 1.3rem;
            background: white;
            box-shadow: 0 2px 12px rgba(0,0,0,0.07);
            margin-bottom: 0.9rem;
            border-left: 6px solid #6366f1;
        }
        .badge {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.78rem;
            color: white;
        }
        .badge-shortlist { background-color: #16a34a; }
        .badge-maybe { background-color: #d97706; }
        .badge-reject { background-color: #dc2626; }

        section[data-testid="stSidebar"] {
            background-color: #111827;
        }
        section[data-testid="stSidebar"] * {
            color: #e5e7eb !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# 🏷️ Hero Header
# =========================================================
st.markdown(
    """
    <div class="hero">
        <h1>🤖 HR Resume Screening AI Agent</h1>
        <p>Upload resumes, paste a job description, and let an AI agent rank, score,
        and shortlist candidates in seconds — powered by GenAI + Agentic reasoning.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# ⚙️ Sidebar — Settings
# =========================================================
with st.sidebar:
    st.header("⚙️ Screening Settings")

    top_k = st.slider(
        "Number of candidates to shortlist for evaluation",
        min_value=1, max_value=20, value=5,
        help="The AI retrieves the top-matching resumes for the job description before scoring them.",
    )

    temperature = st.slider(
        "Model creativity (temperature)",
        min_value=0.0, max_value=1.0, value=0.0, step=0.1,
        help="Lower = more consistent, deterministic scoring. Higher = more varied language.",
    )

    min_score_filter = st.slider(
        "Minimum score to display in results",
        min_value=0, max_value=10, value=0,
    )

    st.markdown("---")
    st.subheader("📌 How it works")
    st.markdown(
        """
        1. Upload one or more resume PDFs
        2. Paste the job description
        3. Click **Run AI Resume Screening**
        4. Review ranked, scored candidates
        5. Export results as CSV
        """
    )

    st.markdown("---")
    st.caption("Agentic AI Demo • Python · LangChain · Streamlit")

# =========================================================
# 📥 Inputs
# =========================================================
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload Resumes")
    uploaded_files = st.file_uploader(
        "Upload multiple resume PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can select multiple PDF files at once.",
    )
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file(s) ready")
        with st.expander("View uploaded files"):
            for f in uploaded_files:
                st.write(f"📄 {f.name}  ·  {round(f.size / 1024, 1)} KB")

with col2:
    st.subheader("📝 Job Description")
    job_description = st.text_area(
        "Paste the Job Description",
        height=220,
        placeholder="Example: Looking for a Data Scientist with Python, ML, SQL, and GenAI exposure...",
        label_visibility="collapsed",
    )
    if job_description.strip():
        st.caption(f"📝 {len(job_description.split())} words")

st.markdown("")
run_clicked = st.button("🚀 Run AI Resume Screening", type="primary", use_container_width=True)

# =========================================================
# 🧠 Helper: parse structured JSON from the LLM safely
# =========================================================
def parse_evaluation(raw_text: str) -> dict:
    """Extract a JSON object from the model response; fall back gracefully."""
    text = raw_text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    return {
        "score": None,
        "strengths": "",
        "weaknesses": "",
        "recommendation": "Unclear",
        "summary": raw_text,
    }


def badge_class(recommendation: str) -> str:
    rec = (recommendation or "").lower()
    if "shortlist" in rec:
        return "badge-shortlist"
    if "maybe" in rec:
        return "badge-maybe"
    return "badge-reject"


# =========================================================
# ▶️ Run Screening
# =========================================================
if run_clicked:

    if not uploaded_files:
        st.warning("⚠️ Please upload at least one resume PDF.")
        st.stop()

    if not job_description.strip():
        st.warning("⚠️ Please provide a Job Description.")
        st.stop()

    # -----------------------------------------------
    # 📄 Load Uploaded Resumes
    # -----------------------------------------------
    documents = []
    progress = st.progress(0, text="Loading resumes...")

    for i, file in enumerate(uploaded_files):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.read())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        for doc in docs:
            doc.metadata["candidate_file"] = file.name

        documents.extend(docs)
        os.remove(tmp_path)
        progress.progress((i + 1) / len(uploaded_files), text=f"Loaded {file.name}")

    progress.empty()
    st.success(f"✅ Loaded {len(documents)} resume page(s) from {len(uploaded_files)} file(s)")

    # -----------------------------------------------
    # 🧠 Vector Store (AI Memory)
    # -----------------------------------------------
    with st.spinner("🧠 Building AI memory (vector database)..."):
        embeddings = OpenAIEmbeddings()
        vectorstore = FAISS.from_documents(documents, embeddings)

    # -----------------------------------------------
    # 🔍 Retrieve Top Matching Resumes
    # -----------------------------------------------
    with st.spinner("🔍 Finding best matching candidates..."):
        k = min(top_k, len(documents))
        top_docs = vectorstore.similarity_search(job_description, k=k)

    st.info(f"📋 Evaluating top {len(top_docs)} candidate page(s)")

    # -----------------------------------------------
    # 🤖 Structured HR AI Agent Prompt
    # -----------------------------------------------
    prompt = PromptTemplate(
        input_variables=["resume", "jd"],
        template="""
You are an HR AI Agent evaluating a resume against a job description.

Job Description:
{jd}

Resume:
{resume}

Respond ONLY with a valid JSON object (no markdown, no extra text) using exactly this shape:
{{
  "score": <integer 0-10>,
  "strengths": "<concise key strengths>",
  "weaknesses": "<concise missing or weak areas>",
  "recommendation": "Shortlist" | "Maybe" | "Reject",
  "summary": "<one or two sentence overall assessment>"
}}

Be concise, unbiased, and professional.
""",
    )

    llm = ChatOpenAI(temperature=temperature)

    # -----------------------------------------------
    # 📊 Evaluate Candidates
    # -----------------------------------------------
    results = []
    eval_progress = st.progress(0, text="Evaluating candidates...")

    for idx, doc in enumerate(top_docs):
        candidate = doc.metadata.get("candidate_file", "Unknown")
        response = llm.invoke(prompt.format(resume=doc.page_content, jd=job_description))
        parsed = parse_evaluation(response.content)
        parsed["candidate"] = candidate
        results.append(parsed)
        eval_progress.progress((idx + 1) / len(top_docs), text=f"Evaluated {candidate}")

    eval_progress.empty()

    # Keep the highest-scoring page per candidate file, sort by score desc
    df = pd.DataFrame(results)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.sort_values("score", ascending=False, na_position="last")
    df = df.drop_duplicates(subset="candidate", keep="first").reset_index(drop=True)
    df_filtered = df[df["score"].fillna(0) >= min_score_filter]

    st.session_state["results_df"] = df_filtered

# =========================================================
# 📊 Results Dashboard
# =========================================================
if "results_df" in st.session_state and not st.session_state["results_df"].empty:
    df = st.session_state["results_df"]

    st.markdown("## 📊 Screening Dashboard")

    m1, m2, m3, m4 = st.columns(4)
    shortlisted = (df["recommendation"].str.lower() == "shortlist").sum()
    maybe = (df["recommendation"].str.lower() == "maybe").sum()
    rejected = (df["recommendation"].str.lower() == "reject").sum()
    avg_score = round(df["score"].mean(), 1) if df["score"].notna().any() else "—"

    with m1:
        st.markdown(f'<div class="metric-card"><h3>{len(df)}</h3>Candidates Evaluated</div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><h3>{shortlisted}</h3>✅ Shortlisted</div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><h3>{maybe}</h3>🤔 Maybe</div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card"><h3>{avg_score}</h3>Average Score</div>', unsafe_allow_html=True)

    st.markdown("")
    st.subheader("📈 Score Comparison")
    chart_df = df[["candidate", "score"]].dropna().set_index("candidate")
    if not chart_df.empty:
        st.bar_chart(chart_df)

    st.subheader("🏆 Ranked Candidates")
    table_df = df[["candidate", "score", "recommendation", "summary"]].rename(
        columns={
            "candidate": "Candidate",
            "score": "Score",
            "recommendation": "Recommendation",
            "summary": "Summary",
        }
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    csv = table_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Results as CSV",
        data=csv,
        file_name=f"resume_screening_results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.markdown("### 🔎 Candidate Details")
    for _, row in df.iterrows():
        score_display = row["score"] if pd.notna(row["score"]) else "N/A"
        st.markdown(
            f"""
            <div class="candidate-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h4 style="margin:0;">📄 {row['candidate']}</h4>
                    <span class="badge {badge_class(row['recommendation'])}">{row['recommendation']}</span>
                </div>
                <p style="margin:0.4rem 0 0 0; font-size:1.4rem; font-weight:700; color:#4f46e5;">
                    Score: {score_display}/10
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"View details — {row['candidate']}"):
            st.markdown(f"**Summary:** {row['summary']}")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**✅ Strengths**")
                st.write(row.get("strengths", "—"))
            with c2:
                st.markdown("**⚠️ Areas of Concern**")
                st.write(row.get("weaknesses", "—"))

elif "results_df" in st.session_state:
    st.warning("No candidates matched your minimum score filter. Try lowering it in the sidebar.")

# =========================================================
# Footer
# =========================================================
st.markdown("---")
st.caption("Agentic AI Demo | HR Resume Screening | Python · LangChain · Streamlit")
