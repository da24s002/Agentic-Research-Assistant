from typing import TypedDict, List, Dict, Annotated
import operator
from langgraph.graph import StateGraph, END
from agents.query_refiner import QueryRefinerAgent
from agents.final_generator import FinalGeneratorAgent
from agents.retrievers import WebRetrieverAgent, ArxivRetrieverAgent
from agents.local_retriever import LocalRetrieverAgent

# Define the state for our graph
class ResearchState(TypedDict):
    user_query: str
    refined_queries: Dict[str, str]
    retrieved_context: Annotated[List[str], operator.add]
    final_report: str

def refine_query_node(state: ResearchState):
    print("Agent: Refining Query...")
    refiner = QueryRefinerAgent()
    # If the user query is very short, the refiner might fail to parse JSON properly depending on the model,
    # but we assume the model handles it gracefully.
    try:
        refined = refiner.refine(state["user_query"])
    except Exception as e:
        print(f"Refiner failed: {e}")
        refined = {
            "web_query": state["user_query"],
            "arxiv_query": state["user_query"],
            "local_query": state["user_query"]
        }
    return {"refined_queries": refined}

def retrieve_web_node(state: ResearchState):
    print(f"Agent: Searching Web for '{state['refined_queries'].get('web_query', '')}'...")
    retriever = WebRetrieverAgent()
    docs = retriever.retrieve(state['refined_queries'].get('web_query', ''))
    return {"retrieved_context": docs}

def retrieve_arxiv_node(state: ResearchState):
    print(f"Agent: Searching ArXiv for '{state['refined_queries'].get('arxiv_query', '')}'...")
    retriever = ArxivRetrieverAgent()
    docs = retriever.retrieve(state['refined_queries'].get('arxiv_query', ''))
    return {"retrieved_context": docs}

def retrieve_local_node(state: ResearchState):
    print(f"Agent: Searching Local PDFs for '{state['refined_queries'].get('local_query', '')}'...")
    retriever = LocalRetrieverAgent()
    docs = retriever.retrieve(state['refined_queries'].get('local_query', ''))
    return {"retrieved_context": docs}

def generate_report_node(state: ResearchState):
    print("Agent: Generating Final Report...")
    generator = FinalGeneratorAgent()
    
    # Deduplication Logic: Remove exact duplicate snippets
    raw_context = state.get("retrieved_context", [])
    unique_context = list(dict.fromkeys(raw_context))
    print(f"Agent: Context deduped from {len(raw_context)} to {len(unique_context)} snippets.")
    
    context_str = "\n\n".join(unique_context)
    report = generator.generate(state["user_query"], context_str)
    return {"final_report": report}

# Build the Graph
workflow = StateGraph(ResearchState)

workflow.add_node("refine_query", refine_query_node)
workflow.add_node("retrieve_web", retrieve_web_node)
workflow.add_node("retrieve_arxiv", retrieve_arxiv_node)
workflow.add_node("retrieve_local", retrieve_local_node)
workflow.add_node("generate_report", generate_report_node)

# Edges
workflow.set_entry_point("refine_query")
# After refining, we can run retrievals (LangGraph runs sequential by default unless we use parallel execution, 
# for simplicity in this setup, we'll route sequentially for now, or just let them all run after refine if we setup parallel edges)
# To run in parallel, we route from refine_query to all three, and then from all three to generate_report.
workflow.add_edge("refine_query", "retrieve_web")
workflow.add_edge("refine_query", "retrieve_arxiv")
workflow.add_edge("refine_query", "retrieve_local")

workflow.add_edge("retrieve_web", "generate_report")
workflow.add_edge("retrieve_arxiv", "generate_report")
workflow.add_edge("retrieve_local", "generate_report")

workflow.add_edge("generate_report", END)

# Compile
app = workflow.compile()
