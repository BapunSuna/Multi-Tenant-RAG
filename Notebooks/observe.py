import os
from dotenv import load_dotenv
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor
from openai import OpenAI

load_dotenv()

# 1. Register Phoenix tracer provider
tracer_provider = register(
    project_name="support-agent",
    endpoint="http://localhost:6006/v1/traces",
)

# 2. Explicitly instrument OpenAI before creating the client
OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)

# 3. Run your OpenAI call
client = OpenAI(
    base_url=os.getenv("AICREDITS_BASE_URL", "https://api.aicredits.in/v1"),
    api_key=os.environ["AICREDITS_API_KEY"],
)

response = client.chat.completions.create(
    model="openai/gpt-6-luna",
    messages=[{"role": "user", "content": "Explain to me what is (gpt-6-luna) architecture"}],
)
print(response.choices[0].message.content)

# 4. Flush spans before short script exits
tracer_provider.force_flush()
