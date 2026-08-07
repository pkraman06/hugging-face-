import os
import gradio as gr
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA

def run_knowledge_agent(hf_token, file_obj, query):
    if not hf_token:
        return "HF token required."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2", huggingfacehub_api_token=hf_token)

    loader = PyPDFLoader(file_obj.name) if file_obj.name.endswith(".pdf") else TextLoader(file_obj.name)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = text_splitter.split_documents(docs)
    vector_db = FAISS.from_documents(chunks, embeddings)

    llm_endpoint = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.3", huggingfacehub_api_token=hf_token)
    llm = ChatHuggingFace(llm=llm_endpoint)

    qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vector_db.as_retriever(search_kwargs={"k": 5}))
    return qa_chain.invoke({"query": query})["result"]

interface = gr.Interface(
    fn=run_knowledge_agent,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.File(label="Upload Document"), gr.Textbox(label="Query")],
    outputs="text",
    title="Personal Knowledge Agent"
)

if __name__ == "__main__":
    interface.launch(share=True)