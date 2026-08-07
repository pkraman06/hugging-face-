import os
import gradio as gr
from datetime import datetime
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain.chains.query_constructor.base import AttributeInfo
from langchain.retrievers.self_query.base import SelfQueryRetriever

def time_aware_query(hf_token, query):
    if not hf_token:
        return "HF Token required."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    docs = [
        Document(page_content="The company profit was $1M.", metadata={"year": 2023, "month": 12}),
        Document(page_content="The company profit is $5M.", metadata={"year": 2026, "month": 2}),
    ]

    embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2", huggingfacehub_api_token=hf_token)
    vectorstore = Chroma.from_documents(docs, embeddings)

    metadata_field_info = [
        AttributeInfo(name="year", description="Year created", type="integer"),
        AttributeInfo(name="month", description="Month created", type="integer"),
    ]

    llm_endpoint = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.3", huggingfacehub_api_token=hf_token)
    llm = ChatHuggingFace(llm=llm_endpoint)

    retriever = SelfQueryRetriever.from_llm(llm, vectorstore, "Internal financial reports", metadata_field_info, verbose=True)
    res = retriever.invoke(f"Today is {datetime.now().strftime('%B %d, %Y')}. {query}")
    return "\n".join([r.page_content for r in res])

interface = gr.Interface(
    fn=time_aware_query,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Query")],
    outputs="text",
    title="Time-Aware Agent"
)

if __name__ == "__main__":
    interface.launch(share=True)