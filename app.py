
import streamlit as st
import hashlib

from extractors import (
    extract_pdf_text,
    extract_docx_text,
    extract_image_text
)

from chunking import split_text_into_chunks
from embeddings import generate_embeddings

from retrieval import retrieve_relevant_chunks
from llm_service import generate_answer


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DocuMind | Document Intelligence",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main application */

.stApp {
    background-color: #F7F8FC;
    color: #20243A;
}

/* Remove default top padding */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Typography */

h1, h2, h3 {
    color: #20243A !important;
    font-weight: 700 !important;
}

p, label, span {
    color: #555D73;
}

/* Header */

.main-header {
    background: linear-gradient(120deg, #282B55, #5356A8);
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 30px;
    color: white;
}

.main-header h1 {
    color: white !important;
    font-size: 32px;
    margin-bottom: 8px;
}

.main-header p {
    color: #E0E2FF;
    font-size: 15px;
    margin-bottom: 0;
}

/* Section cards */

.section-card {
    background: white;
    padding: 24px;
    border-radius: 14px;
    border: 1px solid #E8EAF2;
    margin-bottom: 20px;
}

/* Metric cards */

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E8EAF2;
    min-height: 115px;
}

.metric-label {
    font-size: 13px;
    color: #777F94;
    margin-bottom: 10px;
}

.metric-value {
    font-size: 27px;
    font-weight: 700;
    color: #34366F;
}

/* Upload area */

[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #B8B9E8;
    border-radius: 14px;
    padding: 15px;
}

/* Buttons */

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(120deg, #5557B8, #7475D8);
    color: white !important;
    border: none;
    border-radius: 9px;
    padding: 10px 24px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #41439B;
    border: none;
    color: white !important;
}

/* Text input */

.stTextInput input {
    border-radius: 9px;
    border: 1px solid #DDE0EC;
    background: white;
    padding: 12px;
}

/* Expanders */

.streamlit-expanderHeader {
    background: #F0F1FA;
    border-radius: 9px;
    font-weight: 600;
}

/* Success messages */

.stAlert {
    border-radius: 10px;
}

/* Divider */

hr {
    border-color: #E5E7F0;
}

/* Chunk cards */

.chunk-card {
    background: #F8F9FD;
    border: 1px solid #E5E7F0;
    padding: 16px;
    border-radius: 10px;
    margin-bottom: 12px;
}

/* Answer section */

.answer-card {
    background: white;
    border: 1px solid #DCDDF5;
    border-left: 5px solid #6264C7;
    border-radius: 12px;
    padding: 24px;
    margin-top: 15px;
    line-height: 1.8;
}

/* Footer */

.footer {
    text-align: center;
    color: #9298A9;
    font-size: 12px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# DOCUMENT PROCESSING
# ==========================================

def process_document(uploaded_file):

    file_extension = uploaded_file.name.split(".")[-1].lower()

    with st.spinner("Extracting document content..."):

        uploaded_file.seek(0)

        if file_extension == "pdf":
            extracted_text = extract_pdf_text(uploaded_file)

        elif file_extension == "docx":
            extracted_text = extract_docx_text(uploaded_file)

        elif file_extension in ["jpg", "jpeg", "png"]:
            extracted_text = extract_image_text(uploaded_file)

        else:
            raise ValueError("Unsupported file format.")

    if not extracted_text or not extracted_text.strip():
        raise ValueError("No text extracted from document.")

    with st.spinner("Splitting document into chunks..."):

        chunks = split_text_into_chunks(extracted_text)

    if not chunks:
        raise ValueError("No chunks generated.")

    return extracted_text, chunks


# ==========================================
# EMBEDDING GENERATION
# ==========================================

def create_document_embeddings(chunks):

    with st.spinner("Generating Gemini embeddings..."):

        chunk_embeddings = generate_embeddings(chunks)

    if (
        chunk_embeddings is None
        or len(chunk_embeddings) != len(chunks)
    ):
        raise ValueError("Embedding generation failed.")

    st.session_state["chunk_embeddings"] = chunk_embeddings


# ==========================================
# METRIC CARD
# ==========================================

def metric_card(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    # ======================================
    # HEADER
    # ======================================

    st.markdown("""
    <div class="main-header">
        <h1>📄 DocuMind</h1>
        <p>
            Intelligent document processing and AI-powered
            question answering.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ======================================
    # DOCUMENT UPLOAD
    # ======================================

    st.subheader("Upload Your Document")

    st.caption(
        "Upload a PDF, Word document, or image to get started."
    )

    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "docx", "jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if uploaded_file is None:

        st.markdown("""
        <div class="section-card">
            <h3>Welcome to DocuMind</h3>
            <p>📑 Extract information from PDF and Word documents.</p>
            <p>🖼️ Analyse images using OCR.</p>
            <p>🔍 Find relevant information from your documents.</p>
            <p>💬 Ask questions and receive AI-powered answers.</p>
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "📁 Please upload a document to start."
        )

        return

    # ======================================
    # DOCUMENT IDENTIFICATION
    # ======================================

    file_bytes = uploaded_file.getvalue()

    file_key = hashlib.sha256(file_bytes).hexdigest()

    # Reset previous document data if a new document is uploaded

    if st.session_state.get("file_key") != file_key:

        st.session_state["file_key"] = file_key

        for key in [
            "extracted_text",
            "chunks",
            "chunk_embeddings",
            "retrieved_chunks",
            "answer",
            "last_question"
        ]:

            st.session_state.pop(key, None)

    # ======================================
    # DOCUMENT PROCESSING
    # ======================================

    if "chunks" not in st.session_state:

        try:

            extracted_text, chunks = process_document(
                uploaded_file
            )

            st.session_state["extracted_text"] = extracted_text

            st.session_state["chunks"] = chunks

        except Exception as e:

            st.error(
                f"Document processing failed: {e}"
            )

            return

    # ======================================
    # AUTOMATIC EMBEDDING GENERATION
    # ======================================

    if "chunk_embeddings" not in st.session_state:

        try:

            create_document_embeddings(
                st.session_state["chunks"]
            )

        except Exception as e:

            st.error(
                f"Document processing failed: {e}"
            )

            return

    # ======================================
    # DOCUMENT UPLOAD SUCCESS
    # ======================================

    st.success(
        f"✅ {uploaded_file.name} is ready for questions!"
    )

    st.caption(
        "Your document has been processed successfully. "
        "You can now ask questions about its contents."
    )

    # ======================================
    # QUESTION ANSWERING
    # ======================================

    st.divider()

    st.markdown("""
    <div>
        <h2>💬 Ask Your Document</h2>
        <p>
            Ask anything about your uploaded document.
            DocuMind will find relevant information and generate an answer.
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("question_form"):

        user_question = st.text_input(
            "Your question",
            placeholder="Example: What is the total billing amount?"
        )

        submit_question = st.form_submit_button(
            "🔍 Generate Answer",
            use_container_width=True
        )

    # ======================================
    # PROCESS USER QUESTION
    # ======================================

    if submit_question:

        if not user_question.strip():

            st.warning(
                "Please enter a question."
            )

        else:

            try:

                # RETRIEVE RELEVANT CHUNKS

                with st.spinner(
                    "Searching your document..."
                ):

                    retrieved_chunks = retrieve_relevant_chunks(
                        query=user_question.strip(),
                        chunks=st.session_state["chunks"],
                        embeddings=st.session_state["chunk_embeddings"],
                        top_k=3
                    )

                if not retrieved_chunks:

                    st.warning(
                        "No relevant information found in your document."
                    )

                    st.session_state.pop("answer", None)

                else:

                    st.session_state["retrieved_chunks"] = (
                        retrieved_chunks
                    )

                    # GENERATE ANSWER

                    with st.spinner(
                        "Generating your answer..."
                    ):

                        answer = generate_answer(
                            question=user_question.strip(),
                            retrieved_chunks=retrieved_chunks
                        )

                    st.session_state["answer"] = answer

                    st.session_state["last_question"] = (
                        user_question.strip()
                    )

            except Exception as e:

                st.error(
                    f"Unable to generate an answer: {e}"
                )

    # ======================================
    # DISPLAY GENERATED ANSWER
    # ======================================

    if "answer" in st.session_state:

        st.divider()

        st.subheader("✨ Generated Answer")

        st.caption(
            f"Question: {st.session_state['last_question']}"
        )

        with st.container(border=True):

            st.markdown(
                st.session_state["answer"]
            )

    # ======================================
    # FOOTER
    # ======================================

    st.markdown("""
    <div class="footer">
        DocuMind | AI-Powered Document Intelligence
        <br>
        Built with Streamlit and Google Gemini
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
