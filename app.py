import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_classic.chains.question_answering import load_qa_chain
from langchain_core.prompts import PromptTemplate
import os
from dotenv import load_dotenv

# 1. Configuration & Setup
# Load environment variables from the .env file
load_dotenv()
openrouter_api_key = os.getenv("OPENROUTER_API_KEY")

st.set_page_config(page_title="ChatPDF", layout="wide")
st.title("📚 ChatPDF: AI-Powered Document Q&A System")

@st.cache_resource
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Document Processing Functions
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            if page.extract_text():
                text += page.extract_text()
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    return text_splitter.split_text(text)

def get_vector_store(text_chunks):
    embeddings = get_embedding_model()
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore

# 3. Sidebar UI - Upload & Process
with st.sidebar:
    st.subheader("Your Documents")
    pdf_docs = st.file_uploader(
        "Upload your PDFs here and click on 'Process'", 
        accept_multiple_files=True,
        type=['pdf']
    )
    
    if st.button("Process Documents"):
        if not pdf_docs:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                vectorstore = get_vector_store(text_chunks)
                st.session_state.vectorstore = vectorstore
                st.success("Documents processed and indexed successfully!")

# 4. Main UI - Query & Generation
st.subheader("Ask questions about your documents")
user_question = st.chat_input("What would you like to know?")

if user_question:
    if not openrouter_api_key:
        st.error("OPENROUTER_API_KEY not found. Please check your .env file.")
    elif "vectorstore" not in st.session_state:
        st.error("Please upload and process your PDFs first.")
    else:
        # Display user message in chat bubble
        with st.chat_message("user"):
            st.write(user_question)
            
        # Display assistant response in chat bubble
        with st.chat_message("assistant"):
            with st.spinner("Searching for answers..."):
                vectorstore = st.session_state.vectorstore
                docs = vectorstore.similarity_search(user_question, k=3)
                
                llm = ChatOpenAI(
                    model_name="google/gemma-4-26b-a4b-it:free", 
                    openai_api_base="https://openrouter.ai/api/v1",
                    openai_api_key=openrouter_api_key,
                    temperature=0.3
                )
                
                # Create a strict prompt to prevent hallucination
                prompt_template = """
                Answer the question as detailed as possible strictly using the provided context. 
                If the answer is not contained in the context, clearly state "I cannot answer this based on the uploaded document." Do not try to guess or use outside knowledge.
                
                Context:
                {context}
                
                Question: 
                {question}
                
                Answer:
                """
                prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
                
                # Pass the prompt to the chain
                chain = load_qa_chain(llm, chain_type="stuff", prompt=prompt)
                response = chain.run(input_documents=docs, question=user_question)
                
                st.write(response)
                
                with st.expander("View Source Document Chunks (Context)"):
                    for i, doc in enumerate(docs):
                        st.markdown(f"**Chunk {i+1}:**")
                        st.info(doc.page_content)