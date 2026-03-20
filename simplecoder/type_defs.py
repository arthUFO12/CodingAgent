from typing import Optional, Union, Literal, Annotated, Callable
from langgraph.graph import MessagesState
from pydantic import BaseModel, TypeAdapter, Field

# ============================================================
# Chunk types used for RAG retrieval + file context display
# ============================================================

class GeneralFileChunk(BaseModel):
    """
    A generic (non-Python-aware) chunk of a file.
    Typically produced by line-window chunking for non-.py files.
    """
    # Discriminator field used to parse union types
    kind: Literal["general"] = "general"

    # Stable identifier (often includes file path + hash + span)
    chunk_id: str

    # File path (usually relative to project root)
    path: str

    # 1-indexed line span for this chunk (inclusive)
    start_line: int
    end_line: int

    # Raw text contained in this chunk
    text: str


class PythonFileChunk(BaseModel):
    """
    A Python-specific chunk produced by AST-aware chunking.

    Includes extra metadata (symbol, node_kind, parent_symbol) to help
    retrieval and to describe what the chunk represents semantically.
    """
    kind: Literal["python"] = "python"

    chunk_id: str
    path: str
    start_line: int
    end_line: int
    text: str

    # ------------------------------------------------------------
    # Python-specific retrieval metadata
    # ------------------------------------------------------------

    # Symbol name (function name, class name, method name, or "<module>")
    symbol: str

    # Semantic category of the node being chunked
    node_kind: Literal[
        "module_header",     # module-level imports/constants/docstring region
        "function",          # def foo(...)
        "async_function",    # async def foo(...)
        "class_header",      # class Foo: header and class-level vars/docstring
        "method",            # def Foo.bar(...)
        "async_method",      # async def Foo.bar(...)
    ]

    # For methods, the owning class name; None for top-level functions/modules
    parent_symbol: Optional[str] = None


# Union type used by retrieval + tooling.
# This allows a tool to return either a general chunk or a python chunk.
FileChunk = Union[GeneralFileChunk, PythonFileChunk]

# Pydantic adapter that can parse JSON into the correct union member using "kind".
# Example:
#   {"kind": "python", ...} -> PythonFileChunk
#   {"kind": "general", ...} -> GeneralFileChunk
FILE_CHUNK_ADAPTER = TypeAdapter(Annotated[FileChunk, Field(discriminator="kind")])


# ============================================================
# Tool return payloads
# ============================================================

class MessageUserResult(BaseModel):
    """
    Return type from message_user tool.
    - user_reply: user’s text response (or "continue" as default)
    - permission_status: optional status string when permissions were requested
    """
    user_reply: str
    permission_status: Optional[str] = None


class ReadFileResult(BaseModel):
    """
    Return type from read_file tool.
    The "path" is intended to be RELATIVE to project root (per comment).
    """
    path: str          # RELATIVE ONLY (caller should ensure normalization)
    hash: str          # sha256 of raw bytes
    total_lines: int
    start_line: int    # inclusive (though your read tool uses slicing semantics)
    end_line: int
    text: str          # requested slice of file text


class TickSubTaskResult(BaseModel):
    """
    Return type (planned) for a tick_subtask-like tool.
    NOTE: In your tools.py, tick_subtask currently returns just a str,
    so this model may be for a future/alternate implementation.
    """
    completed_subtask_id: int
    completed_task: bool
    msg: str


# ============================================================
# Planning models
# ============================================================

class AgentSubTask(BaseModel):
    """
    Smallest unit in a plan.
    Each subtask can be ticked off individually.
    """
    id: int = 0
    description: str = Field(..., description="A detailed description of the subtask.")
    finished: bool = False


class AgentTask(BaseModel):
    """
    A task groups related subtasks.
    Task is considered complete once its subtasks are complete (depending on your planner logic).
    """
    name: str = Field(..., description="The name of the task")
    subtasks: list[AgentSubTask] = Field(
        ...,
        description="A list of subactions that need to be completed to mark this task as complete.",
    )
    complete: bool = False


class Plan(BaseModel):
    """
    Full plan for a request: a goal and an ordered list of tasks.
    """
    goal: str = Field(..., description="The end goal that this plan is to achieve.")
    tasks: list[AgentTask] = Field(
        ...,
        description="An ordered list of incremental tasks that lead towards the end goal.",
    )


# ============================================================
# LangGraph state
# ============================================================

class AgentState(MessagesState):
    """
    LangGraph state object that extends MessagesState (which provides `messages`).
    This is the single shared state passed between your graph nodes.

    Fields:
    - file_hashes: cache of file path -> sha256 to detect changes, avoid re-reading, etc.
    - plan/current_task: optional planning structures
    - search_func: function handle for RAG search (e.g., RagEmbedder.search_index)
    - verbose: toggles logging
    - iterations/max_iterations: counters for loop limiting (not shown enforced in workflow yet)
    """
    file_hashes: dict[str, str]

    # Planning state (None if planning disabled)
    plan: Optional[Plan]
    current_task: Optional[AgentTask]

    # Retrieval hook injected into tools like search_codebase
    search_func: Callable[[str, int], list[FileChunk]] | None

    # Logging controls
    verbose: bool

    # Iteration control
    iterations: int
    max_iterations: int
