import os
import gradio as gr
from typing import List
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

class CitedAnswer(BaseModel):
    answer: str = Field(description="The final answer to the user's question.")
    citations: List[int] = Field(description="The indices of the specific chunks used.")

def query_with_citations(hf_token, query):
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

    texts = [
        "The 2024 revenue growth was 15% year-over-year.",
        "Our main risk factor is supply chain fluctuation.",
        "The 2023 strategy focused heavily on cloud expansion."
    ]
    metadatas = [
        {"source": "Annual_Report_2024.pdf"},
        {"source": "Risk_Assessment.pdf"},
        {"source": "Strategic_Plan_2023.pdf"}
    ]
    vectorstore = FAISS.from_texts(texts, embeddings, metadatas=metadatas)

    docs = vectorstore.similarity_search(query, k=3)
    formatted_context = "\n\n".join(f"ID: {i} | Content: {doc.page_content} | Source: {doc.metadata['source']}" for i, doc in enumerate(docs))

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer using only context and populate citations."),
        ("human", f"Context:\n{formatted_context}\n\nQuestion: {query}")
    ])

    chain = prompt | llm.with_structured_output(CitedAnswer)
    result = chain.invoke({})

    final_output = result.answer + "\n\n**Sources:**"
    for idx in set(result.citations):
        if 0 <= idx < len(docs):
            final_output += f"\n- {docs[idx].metadata['source']}"
    return final_output

interface = gr.Interface(
    fn=query_with_citations,
    inputs=[gr.Textbox(label="HuggingFace Token", type="password"), gr.Textbox(label="Query")],
    outputs="text",
    title="RAG with Citation & Source Highlighting"
)

if __name__ == "__main__":
    interface.launch(share=True)