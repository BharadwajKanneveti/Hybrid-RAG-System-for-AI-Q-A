import ollama

class OllamaLLM:

    def __init__(self, model="llama3"):
        self.model = model

    def invoke(self, prompt):

        response = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response["message"]["content"]


def load_llm():
    return OllamaLLM(model="llama3")