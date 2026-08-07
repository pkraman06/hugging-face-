import os
import gradio as gr
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

def code_qa(hf_token, repo_path, query):
    if not hf_token:
        return "HF token required."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    loader = GenericLoader.from_path(repo_path, glob="**/*", suffixes=[".py"], parser=LanguageParser(language=Language.PYTHON))
    raw_docs = loader.load()

    python_splitter = RecursiveCharacterTextSplitter.from_language(language=Language.PYTHON, chunk_size=2000, chunk_overlap=200)
    texts = python_splitter.split_documents(raw_docs)

    embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2", huggingfacehub_api_token=hf_token)
    vectorstore = FAISS.from_documents(texts, embeddings)

    llm_endpoint = HuggingFaceEndpoint(repo_id="bigcode/starcoder2-15b", huggingfacehub_api_token=hf_token, temperature=0.1, max_new_tokens=1024)
    llm = ChatHuggingFace(llm=llm_endpoint)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Use code snippets to answer: {context}"),
        ("human", "{input}")
    ])

    chain = create_retrieval_chain(vectorstore.as_retriever(search_kwargs={"k": 5}), create_stuff_documents_chain(llm, prompt))
    result = chain.invoke({"input": query})
    return result["answer"]

interface = gr.Interface(
    fn=code_qa,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Repo Path", value="./"), gr.Textbox(label="Query")],
    outputs="text",
    title="RAG over Codebase"
)

if __name__ == "__main__":
    interface.launch(share=True)