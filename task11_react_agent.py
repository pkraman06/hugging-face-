import os
import gradio as gr
from langchain import hub
from langchain.agents import AgentExecutor, create_react_agent
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain.tools import tool

@tool
def get_stock_price(ticker: str) -> str:
    """Useful for finding stock prices."""
    prices = {"AAPL": "$185.20", "TSLA": "$175.05", "NVDA": "$890.10"}
    return f"The current price of {ticker} is {prices.get(ticker, 'Unknown')}."

@tool
def calculate_tax(amount: float) -> float:
    """Calculates flat 15% tax."""
    return amount * 0.15

def run_react(hf_token, query):
    if not hf_token:
        return "HF token required."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    llm_endpoint = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.3", huggingfacehub_api_token=hf_token)
    llm = ChatHuggingFace(llm=llm_endpoint)

    tools = [get_stock_price, calculate_tax]
    prompt = hub.pull("hwchase17/react")
    agent = create_react_agent(llm, tools, prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    return executor.invoke({"input": query})["output"]

interface = gr.Interface(
    fn=run_react,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Query")],
    outputs="text",
    title="Reason-Act-Observe (ReAct) Agent"
)

if __name__ == "__main__":
    interface.launch(share=True)