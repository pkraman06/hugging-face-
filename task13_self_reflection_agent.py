import os
import gradio as gr
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import ChatPromptTemplate

def run_reflection(hf_token, topic, iterations):
    if not hf_token:
        return "HF token required."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    llm_endpoint = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.3", huggingfacehub_api_token=hf_token)
    llm = ChatHuggingFace(llm=llm_endpoint)

    generator_prompt = ChatPromptTemplate.from_template("Write a blog intro about {topic}.")
    critic_prompt = ChatPromptTemplate.from_template("Critique this intro:\n\n{draft}")
    editor_prompt = ChatPromptTemplate.from_template("Rewrite draft based on critique:\nDraft: {draft}\nCritique: {critique}")

    draft = (generator_prompt | llm).invoke({"topic": topic}).content
    logs = f"Initial Draft:\n{draft}\n\n"

    for i in range(int(iterations)):
        critique = (critic_prompt | llm).invoke({"draft": draft}).content
        draft = (editor_prompt | llm).invoke({"draft": draft, "critique": critique}).content
        logs += f"--- Iteration {i+1} ---\nCritique: {critique}\nNew Draft: {draft}\n\n"

    return logs

interface = gr.Interface(
    fn=run_reflection,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Topic"), gr.Slider(1, 3, step=1, label="Iterations")],
    outputs="text",
    title="Self-Reflection Agent"
)

if __name__ == "__main__":
    interface.launch(share=True)