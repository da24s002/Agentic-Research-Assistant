from phoenix.evals import LLM
import sys
try:
    llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", provider="huggingface")
    print(dir(llm))
except Exception as e:
    print(repr(e))
