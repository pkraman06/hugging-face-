import os
import gradio as gr
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEndpointEmbeddings

def compare_chunking(hf_token, sample_text):
    if not hf_token:
        return "HF Token required."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    embeddings = HuggingFaceEndpointEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        huggingfacehub_api_token=hf_token,
    )

    fixed_splitter = CharacterTextSplitter(separator="", chunk_size=100, chunk_overlap=20)
    fixed_chunks = fixed_splitter.split_text(sample_text)

    recursive_splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=20)
    recursive_chunks = recursive_splitter.split_text(sample_text)

    semantic_splitter = SemanticChunker(embeddings)
    semantic_chunks = semantic_splitter.create_documents([sample_text])

    output = f"Fixed Chunks ({len(fixed_chunks)}):\n" + "\n---\n".join(fixed_chunks) + "\n\n"
    output += f"Recursive Chunks ({len(recursive_chunks)}):\n" + "\n---\n".join(recursive_chunks) + "\n\n"
    output += f"Semantic Chunks ({len(semantic_chunks)}):\n" + "\n---\n".join([doc.page_content for doc in semantic_chunks])

    return output

interface = gr.Interface(
    fn=compare_chunking,
    inputs=[
        gr.Textbox(label="HuggingFace Token", type="password"),
        gr.Textbox(label="Text to Chunk", lines=10)
    ],
    outputs="text",
    title="Chunking Strategy Comparison"
)

if __name__ == "__main__":
    interface.launch(share=True)