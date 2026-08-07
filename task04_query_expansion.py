import os
import gradio as gr
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain.load import dumps, loads

def query_expansion(hf_token, question):
    if not hf_token:
        return "Token required."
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

    texts = ["2024 revenue grew by 15% due to SaaS sales.", "2023 strategy focused on cloud migration."]
    vectorstore = FAISS.from_texts(texts, embeddings)

    query_expansion_prompt = ChatPromptTemplate.from_template("""
    You are an AI assistant. Generate five different versions of the user question:
    Original question: {question}
    """)

    retriever = MultiQueryRetriever.from_llm(
        retriever=vectorstore.as_retriever(),
        llm=llm,
        prompt=query_expansion_prompt
    )

    documents = retriever.get_relevant_documents(query=question)
    flattened_docs = [dumps(doc) for doc in documents]
    unique_docs = [loads(doc) for doc in set(flattened_docs)]

    res = f"Retrieved {len(unique_docs)} unique documents:\n\n"
    for i, doc in enumerate(unique_docs):
        res += f"Doc {i+1}: {doc.page_content}\n"
    return res

interface = gr.Interface(
    fn=query_expansion,
    inputs=[gr.Textbox(label="HuggingFace Token", type="password"), gr.Textbox(label="Query")],
    outputs="text",
    title="Query Expansion RAG"
)

if __name__ == "__main__":
    interface.launch(share=True)