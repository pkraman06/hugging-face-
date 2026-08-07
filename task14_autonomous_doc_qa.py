import os
import gradio as gr
from typing import List, TypedDict
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph, START

class GraphState(TypedDict):
    question: str
    generation: str
    documents: List[str]

def run_graph_qa(hf_token, question):
    if not hf_token:
        return "HF token required."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    llm_endpoint = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.3", huggingfacehub_api_token=hf_token)
    llm = ChatHuggingFace(llm=llm_endpoint)

    embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2", huggingfacehub_api_token=hf_token)
    vectorstore = FAISS.from_texts(["The project 'Aegis' was launched in 2025."], embeddings)
    retriever = vectorstore.as_retriever()

    def retrieve(state):
        docs = retriever.invoke(state["question"])
        return {"documents": [d.page_content for d in docs]}

    def generate(state):
        prompt = ChatPromptTemplate.from_template("Answer based on: {context}. Question: {question}")
        chain = prompt | llm
        response = chain.invoke({"context": state["documents"], "question": state["question"]})
        return {"generation": response.content}

    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)

    app = workflow.compile()
    res = app.invoke({"question": question})
    return res["generation"]

interface = gr.Interface(
    fn=run_graph_qa,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Question")],
    outputs="text",
    title="Autonomous Document QA Agent (LangGraph)"
)

if __name__ == "__main__":
    interface.launch(share=True)