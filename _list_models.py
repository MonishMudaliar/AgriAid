import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY", "").strip()

print(f"Key: {api_key[:5]}...{api_key[-5:]}")

if not api_key:
    print("No API key found.")
    exit(1)

genai.configure(api_key=api_key)

with open('valid_models_utf8.txt', 'w', encoding='utf-8') as f:
    f.write(f"Key: {api_key[:5]}...{api_key[-5:]}\n\nListing models...\n")
    try:
        found = False
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                f.write(f"- {m.name}\n")
                found = True
        if not found:
            f.write("No models found with generateContent capability.\n")
    except Exception as e:
        f.write(f"Error: {e}\n")
