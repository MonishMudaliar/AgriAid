from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
key = os.getenv("GOOGLE_API_KEY", "").strip()

print(f"Loaded key: '{key}' (Length: {len(key)})")

if not key:
    print("Error: No key found")
    exit(1)

try:
    print("Testing gemini-1.5-flash...")
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=key)
    res = llm.invoke("Hello")
    print(f"Success! Response: {res.content}")
except Exception as e:
    print(f"Failed: {e}")
