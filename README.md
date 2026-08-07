# Hugging Face Task


### Task 01: Multi-PDF RAG System [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task01_multi_pdf_rag.py)

* Loads and parses PDF documents using PyPDFLoader while appending custom metadata like author, date, and topic.


* Splits document text recursively and indexes vector embeddings into a FAISS vector store.


* Executes metadata-filtered document retrieval and answers user queries via Mistral-7B.



### Task 02: CSV + SQL Hybrid RAG Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task02_hybrid_sql_rag.py)

* Converts uploaded CSV files into a SQLite database using SQLAlchemy for quantitative data queries.


* Integrates qualitative document context retrieval via FAISS vector storage.


* Leverages a ReAct agent framework to route queries dynamically between SQL and vector search tools.



### Task 03: Chunking Strategy Comparison [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task03_chunking_strategy.py)

* Demonstrates text splitting using Character, Recursive Character, and Semantic splitters.


* Computes semantic text boundaries dynamically using Hugging Face text embedding distances.


* Provides a comparative interface display to analyze output chunk boundaries across methods.



### Task 04: Query Expansion RAG [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task04_query_expansion.py)

* Uses an LLM prompt to generate five distinct reformulations of a single user input query.


* Retrieves relevant documents across all generated expanded queries using FAISS vector search.


* Deduplicates and flattens retrieved document chunks into a unified response context.



### Task 05: Multi-Vector RAG [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task05_multivector_rag.py)

* Summarizes full-length documents into concise one-sentence descriptions using an LLM pipeline.


* Stores summary embeddings in a FAISS vector store while mapping them to full original texts in memory.


* Queries small summary vectors to retrieve complete original document objects efficiently.



### Task 06: Citation & Source Highlighting [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task06_citation_rag.py)

* Enforces structured JSON output mapping generated answers directly to specific context chunk IDs.


* Embeds text chunks alongside metadata sources using FAISS vector indexing.


* Generates grounded responses and appends explicit document citation lists at the end.



### Task 07: Codebase RAG [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task07_codebase_rag.py)

* Loads Python source files using GenericLoader and LanguageParser for AST-aware code parsing.


* Splits code into structural chunks using language-specific recursive character splitters.


* Queries code embeddings via StarCoder2-15B to answer repository-level technical questions.



### Task 08: Streaming RAG Chatbot [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task08_streaming_rag.py)

* Embeds operational document snippets using Hugging Face embeddings inside a FAISS store.


* Constructs contextual retrieval chains on top of streaming-enabled Mistral-7B endpoints.


* Streams answer generation chunks in real-time directly through a web-based Gradio interface.



### Task 09: Multilingual RAG System [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task09_multilingual_rag.py)

* Indexes cross-lingual documents using paraphrase-multilingual-MiniLM embeddings in FAISS.


* Processes user queries across multiple input languages within a unified prompt structure.


* Generates responses strictly constrained to the user's requested target language.



### Task 10: Tool-Using Research Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task10_tool_research_agent.py)

* Connects Tavily Search API with Mistral-7B to execute real-time web research.


* Adopts the ReAct agent framework to perform iterative search steps and reasoning.


* Formulates well-researched synthesis outputs to answer complex information requests.



### Task 11: ReAct Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task11_react_agent.py)

* Defines custom agent tools for retrieving stock pricing and calculating financial tax.


* Pulls standard LangChain ReAct prompt templates to govern tool selection and reasoning.


* Executes autonomous multi-step observation cycles to answer quantitative questions.



### Task 12: Memory-Augmented Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task12_memory_agent.py)

* Combines SQL message history for short-term chat continuity with FAISS long-term memory.


* Retrieves relevant personal long-term facts based on vector similarity during interaction.


* Generates responses conditioned on both conversation history and long-term context.



### Task 13: Self-Reflection Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task13_self_reflection_agent.py)

* Generates initial content drafts using an LLM text generation prompt.


* Evaluates generated drafts using a separate critic prompt to identify weaknesses.


* Iteratively refines content across user-defined reflection cycles to improve output quality.



### Task 14: Autonomous Document QA Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task14_autonomous_doc_qa.py)

* Constructs a stateful LangGraph workflow with separate document retrieve and generate nodes.


* Embeds target project documentation into FAISS for context-sensitive retrieval.


* Executes linear graph steps to fetch context and output verified factual answers.



### Task 15: Error-Recovering Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task15_error_recovering_agent.py)

* Implements a self-correcting LangGraph loop with structured hallucination grading.


* Evaluates generated answers against retrieved source documents for factual grounding.


* Re-executes document retrieval automatically if a hallucination or factual error is detected.



### Task 16: Task-Decomposition Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task16_task_decomposition_agent.py)

* Accepts broad goals and parses them into structured sub-task execution plans.


* Assigns specific required tools and sequence numbers to every sub-task.


* Outputs well-defined actionable plans using Pydantic structured output models.



### Task 17: Personal Knowledge Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task17_personal_knowledge_agent.py)

* Supports automated parsing and chunking for both uploaded PDF and plain text files.


* Stores document vectors dynamically inside an in-memory FAISS vector database instance.


* Connects a RetrievalQA pipeline to answer user queries based on private document uploads.



### Task 18: Time-Aware Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task18_time_aware_agent.py)

* Attaches temporal metadata attributes like year and month to vector document entries.


* Leverages SelfQueryRetriever to translate natural language time queries into metadata filters.


* Automatically filters documents based on temporal constraints relative to execution dates.



### Task 19: Goal-Driven Autonomous Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task19_goal_autonomous_agent.py)

* Accepts high-level user goals and generates multi-step execution plans automatically.


* Manages internal agent state using a custom task runner class.


* Logs generated action sequences to systematically execute complex workflows.



### Task 20: Uncertainty-Aware Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task20_uncertainty_agent.py)

* Evaluates task goals and outputs structured JSON containing answer strings and confidence scores.


* Parses confidence metrics against an established threshold (0.7) to determine execution safety.


* Triggers clarification questions on low-confidence outputs before executing actions.



### Task 21: Long-Horizon Planning Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task21_long_horizon_agent.py)

* Persists project plans and execution states to local JSON disk files between sessions.


* Tracks multi-step task completion and state progress across extended timeframes.


* Loads existing session states automatically to resume long-horizon planning workflows.



### Task 22: Learning Agent [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/pkraman06/HuggingFace/blob/main/task22_learning_agent.py)

* Evaluates tool selections against environment feedback and task execution success.


* Updates a local JSON strategy memory file with optimal tool mappings upon success.


* Adapts strategy choices dynamically based on recorded historical outcomes.
