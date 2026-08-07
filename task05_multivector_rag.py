import os
import uuid
import gradio as gr
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain.storage import InMemoryStore
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

def run_multivector(hf_token, query):
    if not hf_token:
        return "HF token required."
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

    documents = [
        Document(page_content="Full text about Project Apollo: Detailed engineering specs...", metadata={"title": "Apollo Mission Specs"}),
        Document(page_content="Full text about Project Artemis: Modern lunar exploration...", metadata={"title": "Artemis Program Overview"})
    ]

    chain = (
        {"doc": lambda x: x.page_content}
        | ChatPromptTemplate.from_template("Summarize in one sentence:\n\n{doc}")
        | llm
        | StrOutputParser()
    )
    summaries = chain.batch(documents, {"max_concurrency": 5})

    vectorstore = FAISS.from_texts(["temp"], embeddings)
    store = InMemoryStore()
    id_key = "doc_id"

    retriever = MultiVectorRetriever(vectorstore=vectorstore, docstore=store, id_key=id_key)
    doc_ids = [str(uuid.uuid4()) for _ in documents]

    summary_docs = [Document(page_content=s, metadata={id_key: doc_ids[i]}) for i, s in enumerate(summaries)]
    retriever.vectorstore.add_documents(summary_docs)
    retriever.docstore.mset(list(zip(doc_ids, documents)))

    retrieved_docs = retriever.invoke(query)
    return f"Retrieved Title: {retrieved_docs[0].metadata['title']}\nContent: {retrieved_docs[0].page_content}"

interface = gr.Interface(
    fn=run_multivector,
    inputs=[gr.Textbox(label="HuggingFace Token", type="password"), gr.Textbox(label="Search Query")],
    outputs="text",
    title="Multi-Vector RAG"
)

if __name__ == "__main__":
    interface.launch(share=True)