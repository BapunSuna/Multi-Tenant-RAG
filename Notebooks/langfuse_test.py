import os
from dotenv import load_dotenv
from langfuse import observe
from langfuse.openai import OpenAI  # Import the wrapped OpenAI client class

load_dotenv()

# Configure the client to point to AICredits
client = OpenAI(
    base_url="https://api.aicredits.in/v1",
    api_key=os.getenv("AICREDITS_API_KEY"),
)

@observe()
def story():
    return client.chat.completions.create(
        model="openai/gpt-6-luna",  # AICredits requires the provider prefix
        messages=[{"role": "user", "content": "What is Langfuse?"}],
    ).choices[0].message.content

@observe()
def main():
    return story()

if __name__ == "__main__":
    print(main())
    
