import os
import traceback
from dotenv import load_dotenv

# Optional chatbot dependencies can be missing for lighter installs.
CHATBOT_AVAILABLE = True
try:
    from langchain_community.document_loaders import PyPDFDirectoryLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate
except Exception as e:
    CHATBOT_AVAILABLE = False
    print(f"⚠️ Chatbot dependencies unavailable: {e}")
    # Keep placeholders so API endpoints can return friendly fallback messages.
    PyPDFDirectoryLoader = None
    RecursiveCharacterTextSplitter = None
    HuggingFaceEmbeddings = None
    FAISS = None
    ChatGoogleGenerativeAI = None
    ChatPromptTemplate = None

load_dotenv()

# --- Configuration ---
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY", "AIzaSyBlksM9lytoDAUwpnQGfvM1eXr-3A01Jxk").strip()
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY


DB_FAISS_PATH = 'vectorstore/db_faiss'
KNOWLEDGE_BASE_DIR = 'Knowleadge_base/'   # matches the actual folder name
EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'

# Cache the embeddings model so it's only loaded once
_embeddings = None

def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def create_vector_db():
    """Reads PDFs from the knowledge base folder and creates a FAISS vector store."""
    print("📚 Loading documents from knowledge base...")

    if not os.path.exists(KNOWLEDGE_BASE_DIR):
        print(f"⚠️ Knowledge base folder '{KNOWLEDGE_BASE_DIR}' not found.")
        return False

    pdf_loader = PyPDFDirectoryLoader(KNOWLEDGE_BASE_DIR)
    documents = pdf_loader.load()

    if not documents:
        print("⚠️ No PDFs found in knowledge base folder.")
        return False

    print(f"  Found {len(documents)} pages across PDFs.")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
    texts = text_splitter.split_documents(documents)
    print(f"  Split into {len(texts)} chunks.")

    print("  Creating embeddings (downloads model on first run)...")
    embeddings = _get_embeddings()

    print("  Building FAISS vector store...")
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_FAISS_PATH)
    print(f"✅ Vector store created at '{DB_FAISS_PATH}' with {len(texts)} chunks.")
    return True


def get_rag_response(user_message):
    """Retrieves relevant context from the vector store and generates a
    multilingual response using Google Gemini."""

    if not CHATBOT_AVAILABLE:
        return "Chatbot dependencies are not installed in this environment. Install langchain-community or run without chatbot."

    # Check prerequisites
    if not GEMINI_API_KEY or GEMINI_API_KEY == "fallback_if_not_found":
        return "System error: Gemini API key not configured."

    try:
        # Determine context from vector store if available
        context = ""
        if os.path.exists(DB_FAISS_PATH):
            try:
                embeddings = _get_embeddings()
                db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
                docs = db.similarity_search(user_message, k=3)
                context = "\n".join([doc.page_content for doc in docs])
            except Exception as db_err:
                print(f"⚠️ Vector DB fallback: {db_err}")
                context = ""

        if not context.strip():
            context = "(No relevant knowledge-base context found. Answer using general agricultural knowledge.)"

        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash-lite",
            temperature=0.3,
            google_api_key=GEMINI_API_KEY
        )

        prompt_template = """
You are an expert agricultural assistant for the AgriAid+ platform.
Answer the user's question using the provided context as the primary source.
If the answer is not in the context, use your general agricultural knowledge.
Always reply in the same language as the question.
Keep your responses concise and practical for farmers.

Context:
{context}

User Question: {question}

Answer:
"""
        prompt = ChatPromptTemplate.from_template(prompt_template)
        chain = prompt | llm
        response = chain.invoke({"context": context, "question": user_message})
        return response.content

    except Exception as e:
        error_str = str(e)
        print(f"❌ RAG Error Details: {error_str}")
        traceback.print_exc()
        if "RESOURCE_EXHAUSTED" in error_str or "429" in error_str:
            return "⚠️ API quota limit reached. Please wait and try again."
        return "I'm having trouble processing your request right now. Please try again later."


# Only build vector DB when run directly (not on import)
if __name__ == '__main__':
    create_vector_db()