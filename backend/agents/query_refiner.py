import yaml
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from agents.hf_llm import get_shared_llm
from config import config

def load_prompt(prompt_name: str) -> str:
    # Load from prompts directory
    prompt_path = os.path.join(os.path.dirname(__file__), "..", "prompts", f"{prompt_name}.yaml")
    with open(prompt_path, "r") as f:
        return yaml.safe_load(f)["prompt_template"]

class QueryRefinerAgent:
    def __init__(self, model_name: str = "llama3"):
        # Get the shared HF LLM pipeline
        self.llm = get_shared_llm()
        
        # We append a strong instruction to output JSON if we aren't using a model with a native JSON mode
        json_instruction = config["llm"]["system_prompt_json_mode"]
        self.prompt_template = json_instruction + "\n\n" + load_prompt("query_refiner_v1")
        
        self.prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["user_query"]
        )
        self.parser = JsonOutputParser()
        self.chain = self.prompt | self.llm | self.parser

    def refine(self, query: str) -> dict:
        return self.chain.invoke({"user_query": query})
