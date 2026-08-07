import os
import gradio as gr
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def run_multilingual(hf_token, query):
    if not hf_token:
        return "HF token required."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", huggingfacehub_api_token=hf_token)
    vectorstore = FAISS.from_texts(["The solar system consists of eight planets. Jupiter is the largest."], embeddings)

    llm_endpoint = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.3", huggingfacehub_api_token=hf_token)
    llm = ChatHuggingFace(llm=llm_endpoint)

    prompt = ChatPromptTemplate.from_template("Respond ONLY in requested language:\nContext:\n{context}\n\nQuestion: {question}")
    chain = {"context": vectorstore.as_retriever(), "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()

    return chain.invoke(query)

interface = gr.Interface(
    fn=run_multilingual,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Multilingual Query")],
    outputs="text",
    title="Multilingual RAG System"
)

if __name__ == "__main__":
    interface.launch(share=True)