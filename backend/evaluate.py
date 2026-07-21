import pandas as pd
from phoenix.evals.metrics import FaithfulnessEvaluator, CorrectnessEvaluator
import asyncio
from phoenix.evals import evaluate_dataframe
import asyncio
from agents.hf_llm import get_shared_llm
import os

class LocalHFEvaluator:
    def __init__(self, pipeline, model_name="Qwen/Qwen2.5-1.5B-Instruct"):
        self.pipeline = pipeline
        self.model = model_name
        
    def generate_classification(self, prompt, labels, include_explanation=True, **kwargs):
        content = ""
        for msg in prompt:
            if isinstance(msg, dict):
                content += msg.get('content', '')
            else:
                try:
                    content += msg.content
                except:
                    content += str(msg)
                    
        content += "\nProvide a JSON response with 'label' and 'explanation' keys."
        
        res = self.pipeline.invoke(content)
        res_str = res.content if hasattr(res, 'content') else str(res)
            
        res_lower = res_str.lower()
        chosen = labels[0]
        for l in labels:
            if l.lower() in res_lower:
                chosen = l
                break
                
        return {"label": chosen, "explanation": res_str}
        
    async def async_generate_classification(self, *args, **kwargs):
        return await asyncio.to_thread(self.generate_classification, *args, **kwargs)


# Example of offline evaluation using LLM-as-a-judge
def run_evaluation():
    print("Setting up LLM evaluator (Hugging Face)...")
    
    # Use HuggingFace pipeline as the judge
    eval_model = get_shared_llm()

    # We mock some test data that would typically come from our system traces
    # Phoenix standard columns: input, reference, output
    data = {
        "input": ["What are multi-agent systems?"],
        "context": ["Multi-agent systems consist of multiple interacting intelligent agents."],
        "output": ["A multi-agent system involves several interacting AI agents working together."]
    }
    df = pd.DataFrame(data)
    
    print("Running Correctness and Faithfulness Evals...")
    
    # Initialize evaluators with custom local HF adapter
    adapted_model = LocalHFEvaluator(eval_model)
    qa_evaluator = CorrectnessEvaluator(llm=adapted_model)
    faithfulness_evaluator = FaithfulnessEvaluator(llm=adapted_model)

    # Run evals
    try:
        results_df = evaluate_dataframe(
            dataframe=df,
            evaluators=[qa_evaluator, faithfulness_evaluator]
        )
        print("\nEvaluation Results:")
        print(results_df.head())
    except Exception as e:
        print(f"Evaluation failed: {e}")

if __name__ == "__main__":
    run_evaluation()
