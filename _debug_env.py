import os
from dotenv import load_dotenv

# Try loading from current directory
load_dotenv()
key = os.getenv("GOOGLE_API_KEY")
print(f"Loaded key via load_dotenv(): '{key}'") # Prints key with quotes to see whitespace

# Try manual read
try:
    with open('.env', 'r') as f:
        content = f.read().strip()
        print(f"Raw .env content: '{content}'")
except Exception as e:
    print(f"Could not read .env: {e}")
