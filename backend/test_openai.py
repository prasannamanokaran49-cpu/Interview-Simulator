import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
print(f"API Key present: {bool(api_key)}")

try:
    llm = ChatOpenAI(api_key=api_key)
    response = llm.invoke("Say hello")
    print("Response:", response.content)
except Exception as e:
    print("Error:", e)
