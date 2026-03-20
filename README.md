# simplecoder

`simplecoder` is an autonomous coding agent designed to interact with a codebase, perform complex tasks involving multiple files, and provide helpful code edits. It leverages LangGraph for its core workflow and uses LLMs (specifically Gemini via Google GenAI) for planning, task execution, and retrieval-augmented generation (RAG).

## Key Components

- **`main.py`**: The CLI entry point for the agent, providing various configuration options.
- **`agent.py`**: Defines the LangGraph workflow, task management, and core agent logic.
- **`tools.py`**: A suite of tools for file manipulation, RAG search, and user interaction.
- **`planner.py`**: Generates structured, step-by-step plans for complex user requests.
- **`rag.py`**: Implements a RAG system with AST-aware chunking for Python files and FAISS-based search.
- **`context.py`**: Manages conversation history by summarizing older messages to keep the context window efficient.
- **`permissions.py`**: Handles fine-grained file read/write access permissions.
- **`type_defs.py`**: Contains Pydantic models for structured data exchange across the module.

## Features

- **Autonomous Task Execution**: The agent can break down complex requests into a plan and execute tasks using its toolset.
- **Context-Aware RAG**: Uses semantic search to retrieve relevant code snippets, with specialized handling for Python code structure.
- **Dynamic Context Management**: Summarizes long conversation histories to ensure the agent maintains focus on the most relevant information.
- **Configurable Workflow**: Supports planning-based or reactive execution modes, with optional RAG indexing and adjustable iteration limits.
- **Permission System**: Built-in safeguards for file access to ensure the agent operates within designated directories.
