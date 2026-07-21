import pandas as pd
from phoenix.evals.metrics import FaithfulnessEvaluator, CorrectnessEvaluator
from phoenix.evals import evaluate_dataframe
import asyncio
from agents.hf_llm import get_shared_llm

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
                    
        # call the model
        res = self.pipeline.invoke(content)
        if hasattr(res, 'content'):
            res_str = res.content
        else:
            res_str = str(res)
            
        res_lower = res_str.lower()
        chosen = labels[0]
        for l in labels:
            if l.lower() in res_lower:
                chosen = l
                break
                
        return {"label": chosen, "explanation": res_str}
        
    async def async_generate_classification(self, *args, **kwargs):
        return await asyncio.to_thread(self.generate_classification, *args, **kwargs)

def test():
    pipeline = get_shared_llm()
    eval_model = LocalHFEvaluator(pipeline)
    
    qa_evaluator = CorrectnessEvaluator(llm=eval_model)
    faithfulness_evaluator = FaithfulnessEvaluator(llm=eval_model)
    
    data = {
        "input": ["What are multi-agent systems?"],
        "reference": ["Multi-agent systems consist of multiple interacting intelligent agents."],
        "output": ["A multi-agent system involves several interacting AI agents working together."]
    }
    df = pd.DataFrame(data)
    
    results_df = evaluate_dataframe(
        dataframe=df,
        evaluators=[qa_evaluator, faithfulness_evaluator]
    )
    print(results_df.head())

if __name__ == "__main__":
    test()
