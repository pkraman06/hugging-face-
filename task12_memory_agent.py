import os
import gradio as gr
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.memory import VectorStoreRetrieverMemory

def run_memory_agent(hf_token, session_id, user_input):
    if not hf_token:
        return "HF token required."
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    llm_endpoint = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.3", huggingfacehub_api_token=hf_token)
    llm = ChatHuggingFace(llm=llm_endpoint)

    embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2", huggingfacehub_api_token=hf_token)
    vectorstore = FAISS.from_texts(["User's favorite programming language is Python.", "User lives in New York."], embeddings)
    ltm_memory = VectorStoreRetrieverMemory(retriever=vectorstore.as_retriever(search_kwargs={"k": 1}))

    prompt = ChatPromptTemplate.from_messages([
        ("system", "LTM Context: {ltm_context}"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    ltm_context = ltm_memory.load_memory_variables({"prompt": user_input})["history"]
    chain = prompt | llm

    with_message_history = RunnableWithMessageHistory(
        chain,
        lambda s_id: SQLChatMessageHistory(session_id=s_id, connection_string="sqlite:///memory.db"),
        input_messages_key="input",
        history_messages_key="history"
    )

    response = with_message_history.invoke(
        {"input": user_input, "ltm_context": ltm_context},
        config={"configurable": {"session_id": session_id}}
    )
    return response.content

interface = gr.Interface(
    fn=run_memory_agent,
    inputs=[gr.Textbox(label="HF Token", type="password"), gr.Textbox(label="Session ID", value="user_1"), gr.Textbox(label="Input")],
    outputs="text",
    title="Memory-Augmented Agent"
)

if __name__ == "__main__":
    interface.launch(share=True)