from langchain_huggingface import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from config import config
import torch

_SHARED_LLM = None

def get_shared_llm():
    """
    Returns a singleton instance of the Hugging Face Pipeline LLM.
    This ensures we only load the large model weights into RAM once.
    """
    global _SHARED_LLM
    if _SHARED_LLM is None:
        model_id = config["llm"]["model_id"]
        print(f"Loading HuggingFace model '{model_id}'. This may take a moment if it's downloading...")
        
        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        
        # Determine device (CPU for most local machines unless CUDA is available)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32 if device == "cpu" else torch.float16,
            device_map="auto" if device == "cuda" else None
        )
        if device == "cpu":
            model.to("cpu")

        # Create a text-generation pipeline
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=config["llm"]["max_new_tokens"],
            temperature=config["llm"]["temperature"],
            do_sample=True,
            return_full_text=False # Don't return the prompt
        )
        
        _SHARED_LLM = HuggingFacePipeline(pipeline=pipe)
        print("Model loaded successfully.")
        
    return _SHARED_LLM
