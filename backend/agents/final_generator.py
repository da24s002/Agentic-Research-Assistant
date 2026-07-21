import yaml
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from agents.hf_llm import get_shared_llm

def load_prompt(prompt_name: str) -> str:
    prompt_path = os.path.join(os.path.dirname(__file__), "..", "prompts", f"{prompt_name}.yaml")
    with open(prompt_path, "r") as f:
        return yaml.safe_load(f)["prompt_template"]

class FinalGeneratorAgent:
    def __init__(self, model_name: str = "llama3"):
        self.prompt_template = load_prompt("final_generator_v1")
        self.prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["user_query", "context"]
        )
        
        # Get the shared HF LLM pipeline
        self.llm = get_shared_llm()
        
        self.chain = self.prompt | self.llm | StrOutputParser()

    def generate(self, user_query: str, context: str) -> str:
        return self.chain.invoke({
            "user_query": user_query,
            "context": context
        })
