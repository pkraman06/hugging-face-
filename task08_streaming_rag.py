import os
import gradio as gr
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def stream_rag(hf_token, query):
    if not hf_token:
        yield "HF Token required."
        return
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2", huggingfacehub_api_token=hf_token)
    vectorstore = FAISS.from_texts(["The company policy starts June 1st, 2026.", "Remote work is limited to 2 days/week."], embeddings)

    llm_endpoint = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.3",
        huggingfacehub_api_token=hf_token,
        temperature=0.1,
        streaming=True,
    )
    llm = ChatHuggingFace(llm=llm_endpoint)

    prompt = ChatPromptTemplate.from_template("Context:\n{context}\n\nQuestion: {question}")
    rag_chain = {"context": vectorstore.as_retriever() | (lambda docs: "\n\n".join(d.page_content for d in docs)), "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()

    full_resp = ""
    for chunk in rag_chain.stream(query):
        full_resp += chunk
        yield full_resp

interface = gr.Interface(
    fn=stream_rag,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Query")],
    outputs="text",
    title="Streaming RAG Chatbot"
)

if __name__ == "__main__":
    interface.launch(share=True)