from workflow.services.LLM import llm


try:
    response = llm.invoke("Reply with exactly: OK")
    print("Groq responded:", response.content)
except Exception as error:
    print(f"Groq request failed: {type(error).__name__}: {error}")