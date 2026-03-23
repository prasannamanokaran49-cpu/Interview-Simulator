import os
from dotenv import load_dotenv
load_dotenv()

print("OPENAI_API_KEY loaded:", bool(os.getenv('OPENAI_API_KEY')))
print("GOOGLE_API_KEY loaded:", bool(os.getenv('GOOGLE_API_KEY')))
print("Keys present:", os.getenv('OPENAI_API_KEY')[:10] + '...' if os.getenv('OPENAI_API_KEY') else 'MISSING')
print("Gemini key present:", os.getenv('GOOGLE_API_KEY')[:10] + '...' if os.getenv('GOOGLE_API_KEY') else 'MISSING')
