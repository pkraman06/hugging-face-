import os
import gradio as gr
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub

def research_agent(hf_token, tavily_key, query):
    if not hf_token or not tavily_key:
        return "Both HF Token and Tavily Key required."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token
    os.environ["TAVILY_API_KEY"] = tavily_key

    tools = [TavilySearchResults(k=3)]
    llm_endpoint = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.3", huggingfacehub_api_token=hf_token)
    llm = ChatHuggingFace(llm=llm_endpoint)

    prompt = hub.pull("hwchase17/react")
    agent = create_react_agent(llm, tools, prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

    return executor.invoke({"input": query})["output"]

interface = gr.Interface(
    fn=research_agent,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Tavily Key", type="password"), gr.Textbox(label="Query")],
    outputs="text",
    title="Tool-Using Research Agent"
)

if __name__ == "__main__":
    interface.launch(share=True)