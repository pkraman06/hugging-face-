import os
import pandas as pd
import gradio as gr
from sqlalchemy import create_engine
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.tools import Tool
from langchain import hub
from langchain.agents import AgentExecutor, create_react_agent

def run_hybrid_agent(hf_token, csv_file, query):
    if not hf_token:
        return "Please provide a valid Hugging Face API Token."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    llm_endpoint = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.3",
        huggingfacehub_api_token=hf_token,
        temperature=0.1,
        max_new_tokens=512,
    )
    llm = ChatHuggingFace(llm=llm_endpoint)
    embeddings = HuggingFaceEndpointEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        huggingfacehub_api_token=hf_token,
    )

    df = pd.read_csv(csv_file.name)
    engine = create_engine("sqlite:///data.db")
    df.to_sql("sales", engine, index=False, if_exists="replace")
    db = SQLDatabase(engine)

    sql_agent = create_sql_agent(llm, db=db, agent_type="zero-shot-react-description", verbose=False)

    texts = ["The company plans to expand into EMEA in 2025.", "Risk factors include high inflation."]
    vectorstore = FAISS.from_texts(texts, embeddings)
    retriever = vectorstore.as_retriever()

    def vector_search(q: str):
        docs = retriever.get_relevant_documents(q)
        return "\n".join([d.page_content for d in docs])

    tools = [
        Tool(name="Sales_Database", func=lambda q: sql_agent.run(q), description="Useful for quantitative sales questions."),
        Tool(name="Knowledge_Base", func=vector_search, description="Useful for qualitative strategy questions.")
    ]

    prompt = hub.pull("hwchase17/react")
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

    response = agent_executor.invoke({"input": query})
    return response["output"]

interface = gr.Interface(
    fn=run_hybrid_agent,
    inputs=[
        gr.Textbox(label="HuggingFace Token", type="password"),
        gr.File(label="Upload CSV Data"),
        gr.Textbox(label="Query")
    ],
    outputs="text",
    title="CSV + SQL Hybrid RAG Agent"
)

if __name__ == "__main__":
    interface.launch(share=True)