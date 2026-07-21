from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn
import os
import json
import subprocess

# Force Phoenix to route traces to the local 6006 port instead of 4317
# This must happen before importing phoenix/opentelemetry libraries!
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "http://127.0.0.1:6006/v1/traces"

import phoenix as px
from phoenix.otel import register
from openinference.instrumentation.langchain import LangChainInstrumentor
from graph import app as workflow_app

# Start Phoenix session for local tracking
session = px.launch_app(port=6006)

# Instrument Langchain to send traces to Phoenix
try:
    tracer_provider = register(
        project_name="default",
        endpoint="http://127.0.0.1:6006/v1/traces"
    )
    LangChainInstrumentor(tracer_provider=tracer_provider).instrument()
except Exception as e:
    print(f"Instrumentation failed: {e}")

app = FastAPI(title="Research Buddy API")

class ResearchRequest(BaseModel):
    query: str

@app.post("/api/research")
async def run_research(request: ResearchRequest):
    # Execute the LangGraph workflow
    print(f"Starting research for: {request.query}")
    final_state = workflow_app.invoke({"user_query": request.query})
    
    return {
        "query": final_state["user_query"],
        "refined_queries": final_state.get("refined_queries", {}),
        "report": final_state.get("final_report", "")
    }

@app.get("/api/health")
async def health_check():
    return {"status": "ok", "phoenix_url": session.url}

# We will serve the vanilla frontend from a 'frontend' directory
frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend")
os.makedirs(frontend_path, exist_ok=True)

# Mount the static directory
app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")

if __name__ == "__main__":
    # Removed reload=True to prevent uvicorn from spanning 2 processes that conflict on Phoenix port bindings
    uvicorn.run("main:app", host="0.0.0.0", port=8000)
