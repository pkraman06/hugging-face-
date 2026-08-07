import os
import gradio as gr
from typing import List, TypedDict
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.pydantic_v1 import BaseModel, Field
from langgraph.graph import END, StateGraph, START

class GraphState(TypedDict):
    question: str
    generation: str
    documents: List[str]
    loop_count: int

class GradeHallucinations(BaseModel):
    binary_score: str = Field(description="Answer grounded in facts: 'yes' or 'no'")

def run_recovery_agent(hf_token, question):
    if not hf_token:
        return "HF token required."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    llm_endpoint = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.3", huggingfacehub_api_token=hf_token)
    llm = ChatHuggingFace(llm=llm_endpoint)
    hallucination_grader = llm.with_structured_output(GradeHallucinations)

    def retrieve(state):
        return {"documents": ["The 2024 revenue was $10M."], "loop_count": state.get("loop_count", 0) + 1}

    def generate(state):
        return {"generation": "The 2024 revenue was $10M." if state.get("loop_count", 0) > 1 else "The 2024 revenue was $12M."}

    def check_hallucination(state):
        res = hallucination_grader.invoke(f"Facts: {state['documents']} \nAnswer: {state['generation']}")
        if res.binary_score == "yes" or state["loop_count"] > 2:
            return "useful"
        return "hallucination"

    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_conditional_edges("generate", check_hallucination, {"useful": END, "hallucination": "retrieve"})

    app = workflow.compile()
    res = app.invoke({"question": question, "loop_count": 0})
    return f"Final Answer: {res['generation']}\nTotal Loops: {res['loop_count']}"

interface = gr.Interface(
    fn=run_recovery_agent,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Question")],
    outputs="text",
    title="Error-Recovering Agent"
)

if __name__ == "__main__":
    interface.launch(share=True)