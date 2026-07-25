# ChatPDF: AI-Powered Document Q&A System

An AI-powered Document Question Answering System that utilizes the Retrieval-Augmented Generation (RAG) architecture to extract, index, and query information from uploaded PDF documents. 

This project allows users to upload PDFs and ask natural language questions about the document's contents. It uses a completely free, local embedding model for data privacy and vectorization, paired with an OpenRouter LLM for high-quality response generation.

## 🚀 Features
* **PDF Processing:** Extracts raw text from multiple uploaded PDF files simultaneously.
* **Smart Chunking:** Splits text into manageable, overlapping chunks using LangChain to maintain context without exceeding token limits.
* **Local Embeddings:** Uses Hugging Face's lightweight `all-MiniLM-L6-v2` model locally to convert text into vector embeddings at zero cost.
* **Vector Database:** Utilizes FAISS (Facebook AI Similarity Search) to store and instantly retrieve the most semantically relevant document chunks.
* **LLM Integration:** Connects to OpenRouter's free Google Gemma model to generate accurate, context-aware answers based strictly on the retrieved data.
* **Source Transparency:** Displays the exact document chunks used by the AI to generate its answer, ensuring verifiable and grounded responses.

## 🛠️ Tech Stack
* **Frontend UI:** Streamlit
* **Orchestration:** LangChain (`langchain`, `langchain-text-splitters`, `langchain-classic`)
* **Text Extraction:** PyPDF2
* **Embeddings:** HuggingFace (`sentence-transformers`)
* **Vector Store:** FAISS
* **LLM API:** OpenRouter API 

---

## 💻 Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/akulgarg7/ChatPDF.git
cd ChatPDF
```

### 2. Create a Virtual Environment
It is highly recommended to use a virtual environment to manage dependencies.
```bash
python -m venv env
# On Windows:
env\Scripts\activate
# On macOS/Linux:
source env/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
This project requires an OpenRouter API key to function. 
1. Create a file named `.env` in the root directory.
2. Add your OpenRouter API key to the file:
```env
OPENROUTER_API_KEY=your_api_key_here
```

---

## 🏃‍♂️ How to Run the Application

1. Ensure your virtual environment is active.
2. Run the Streamlit application:
```bash
streamlit run app.py
```
3. Open your browser and navigate to `http://localhost:8501`.
4. Upload one or more PDF documents in the sidebar and click **Process Documents**.
5. Once indexed, type your question into the main chat interface to receive insights grounded directly in your documents!

---

## 📁 Project Structure
```text
ChatPDF/
├── app.py                  # Main application script and UI
├── requirements.txt        # Python dependencies
├── .env.example            # Template for environment variables
├── .gitignore              # Ignored files and folders
└── sample_document.pdf     # Test document for evaluation
```