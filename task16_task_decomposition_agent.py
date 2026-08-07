import os
import gradio as gr
from typing import List
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field

class SubTask(BaseModel):
    task_id: int
    description: str = Field(description="Action to take.")
    tool_required: str = Field(description="Tool to use.")

class TaskPlan(BaseModel):
    objective: str
    sub_tasks: List[SubTask]

def decompose(hf_token, objective):
    if not hf_token:
        return "HF Token required."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    llm_endpoint = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.3", huggingfacehub_api_token=hf_token)
    llm = ChatHuggingFace(llm=llm_endpoint)

    prompt = ChatPromptTemplate.from_template("Break down objective: {objective}")
    decomposer_chain = prompt | llm.with_structured_output(TaskPlan)

    plan = decomposer_chain.invoke({"objective": objective})
    res = f"Objective: {plan.objective}\n\nSub-Tasks:\n"
    for task in plan.sub_tasks:
        res += f"Task {task.task_id}: {task.description} [{task.tool_required}]\n"
    return res

interface = gr.Interface(
    fn=decompose,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Objective")],
    outputs="text",
    title="Task-Decomposition Agent"
)

if __name__ == "__main__":
    interface.launch(share=True)