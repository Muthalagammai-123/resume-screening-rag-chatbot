# Instructions for using Ollama with Mistral

1. Install Ollama from https://ollama.com/download
2. Pull the Mistral model:
   ollama pull mistral
3. Start the Ollama server (usually starts automatically):
   ollama serve
4. In your Python environment, ensure you have the latest langchain_community package:
   pip install --upgrade langchain_community
5. Update your code to use:

from langchain_community.llms import Ollama
llm = Ollama(model="mistral")

No API token is required. The model will run locally.
