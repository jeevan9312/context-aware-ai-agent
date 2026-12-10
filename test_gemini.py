print("TEST SCRIPT STARTED")
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

model = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash"
)

response = model.invoke(
    "Explain what a context-aware AI agent is in three sentences."
)

print(response.text)