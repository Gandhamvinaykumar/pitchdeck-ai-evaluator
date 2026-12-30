
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

model = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

print("Testing Groq JSON mode...")

response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "user",
            "content": 'Return JSON with status set to "success".'
        }
    ],
    temperature=0.1,
    max_tokens=200,
    response_format={"type": "json_object"}
)

print("JSON response:")
print(response.choices[0].message.content)
