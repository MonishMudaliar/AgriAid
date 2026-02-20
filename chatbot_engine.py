import os
import traceback
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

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

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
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

    # Check prerequisites
    if not os.path.exists(DB_FAISS_PATH):
        return ("Knowledge base not initialized yet. "
                "Please wait while the system sets up, then try again.")

    if not GEMINI_API_KEY or GEMINI_API_KEY == "fallback_if_not_found":
        return "System error: Gemini API key not configured."

    try:
        # Load vector store
        embeddings = _get_embeddings()
        db = FAISS.load_local(DB_FAISS_PATH, embeddings,
                              allow_dangerous_deserialization=True)

        # Retrieve top 3 relevant chunks
        docs = db.similarity_search(user_message, k=3)
        context = "\n".join([doc.page_content for doc in docs])

        # Initialize Gemini LLM (Try 2.5-flash-lite first -> Fallback to 2.0-flash-lite)
        try:
            llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash-lite",
                temperature=0.3,
                google_api_key=GEMINI_API_KEY
            )
            # Prompt template
            prompt_template = """
You are an expert agricultural assistant for the AgriAid+ platform.
Answer the user's question using the provided context as a primary source.
However, if the answer is NOT in the context, use your own general agricultural knowledge to answer helpfully.
DO NOT say "I don't have information on that". Instead, provide the best possible answer you can.

CRITICAL INSTRUCTION: You MUST detect the language the user is speaking in, and reply in the EXACT SAME LANGUAGE.
For example, if the user asks in Hindi, reply in Hindi. If in Marathi, reply in Marathi. If in English, reply in English.

Keep your answers concise, helpful, and practical for farmers.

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
            if "NOT_FOUND" in error_str or "404" in error_str or "400" in error_str or "INVALID_ARGUMENT" in error_str or "RESOURCE_EXHAUSTED" in error_str or "429" in error_str:
                print(f"⚠️ gemini-2.5-flash-lite failed ({error_str[:100]}...), falling back to gemini-2.0-flash-lite...")
                try:
                    # Fallback to gemini-2.0-flash-lite
                    llm = ChatGoogleGenerativeAI(
                        model="gemini-2.0-flash-lite",
                        temperature=0.3,
                        google_api_key=GEMINI_API_KEY
                    )
                    chain = prompt | llm
                    response = chain.invoke({"context": context, "question": user_message})
                    return response.content
                except Exception as fallback_error:
                    print(f"❌ Fallback also failed: {fallback_error}")
                    # Return a friendly message instead of crashing
                    if "429" in str(fallback_error) or "RESOURCE_EXHAUSTED" in str(fallback_error):
                        return "⚠️ I'm currently receiving too many requests (Google API Quota Exceeded). Please wait about 30-60 seconds and try again."
                    return "I'm having trouble connecting to the AI right now. Please try again later."
            else:
                raise e

    except Exception as e:
        print(f"❌ RAG Error Details: {str(e)}")
        traceback.print_exc()
        return f"I'm having trouble processing your question (Error: {str(e)}). Please check API key/quota."


# Only build vector DB when run directly (not on import)
if __name__ == '__main__':
    create_vector_db()