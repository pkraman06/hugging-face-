import os
import gradio as gr
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

def run_rag(hf_token, pdf_file, author, date, topic, query):
    if not hf_token:
        return "Please provide a valid Hugging Face API Token."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    embeddings = HuggingFaceEndpointEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        huggingfacehub_api_token=hf_token,
    )

    loader = PyPDFLoader(pdf_file.name)
    docs = loader.load()

    for doc in docs:
        doc.metadata.update({"author": author, "date": date, "topic": topic})

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(docs)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3, "filter": {"author": author} if author else {}})
    llm_endpoint = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.3",
        huggingfacehub_api_token=hf_token,
        temperature=0.1,
        max_new_tokens=512,
    )
    llm = ChatHuggingFace(llm=llm_endpoint)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Use the retrieved context to answer the question: {context}"),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    response = rag_chain.invoke({"input": query})
    return response["answer"]

interface = gr.Interface(
    fn=run_rag,
    inputs=[
        gr.Textbox(label="HuggingFace Token", type="password"),
        gr.File(label="Upload PDF"),
        gr.Textbox(label="Author"),
        gr.Textbox(label="Date"),
        gr.Textbox(label="Topic"),
        gr.Textbox(label="Query")
    ],
    outputs="text",
    title="Multi-PDF RAG System with Metadata Filtering"
)

if __name__ == "__main__":
    interface.launch(share=True)