from typing import Optional, Literal, Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from pydantic import Field, BaseModel
import os
import hashlib

from simplecoder.permissions import check_perms, add_permission
from simplecoder.type_defs import ReadFileResult, TickSubTaskResult, MessageUserResult, FileChunk, AgentState

# Root directory that all file operations are constrained to
PROJECT_ROOT = os.getenv("AGENT_HOME_DIRECTORY")

# Files hidden from directory listings (used by RAG system internals)
INVISIBLE_FILES = ["chunks.jsonl", "chunk_indices.npy"]


class PermissionRequest(BaseModel):
    """
    Structured object used when the agent asks the user for read/write permission.
    """
    type: Literal["read", "write"] = Field(..., description="Whether the permission request is to read or write.")
    path: str = Field(..., description="The full path to the file or directory you are requesting permissions for.")


def normalize_path(path: str):
    """
    Converts a relative path into an absolute path rooted at PROJECT_ROOT.
    Prevents the agent from escaping the project directory.
    """
    return os.path.abspath(os.path.join(PROJECT_ROOT, path))


# ---------------------------------------------------
# FILE SYSTEM TOOLS
# ---------------------------------------------------

@tool
def make_dir(path: str) -> str:
    """Make a directory, creating parent directories if needed."""
    n_path = normalize_path(path)

    # Permission check
    if not check_perms(n_path, "w"):
        return "You do not have permissions to create files here."

    if os.path.exists(n_path):
        return "This directory already exists. Try a different location."

    os.makedirs(n_path)
    return "Directory successfully created."


@tool
def create_file(path: str, text: Optional[str] = None) -> str:
    """Create a file at the specified path, optionally writing to it."""
    n_path = normalize_path(path)

    if not check_perms(n_path, "w"):
        return "You do not have permissions to create files here."

    if os.path.exists(n_path):
        return "This file already exists. Try a different path."

    dir_name = os.path.dirname(n_path)
    if not os.path.exists(dir_name):
        return "This location does not exist. Create a directory first"

    # Write file contents
    with open(n_path, mode="w") as file:
        if text:
            file.write(text)

    return f"Successfully wrote to {path}."


@tool
def edit_file(path: str, text: str, line_start: int, line_end: int | None) -> str:
    """
    Replace or insert lines in a file.

    - Lines are 1-indexed.
    - If line_end is None → insertion at line_start.
    - Otherwise replaces line_start through line_end inclusive.
    """
    n_path = normalize_path(path)

    if not os.path.isfile(n_path):
        return f"{path} is not a file."

    if not check_perms(n_path, "w"):
        return "You do not have permissions to edit this file here."

    if line_start < 0 or (line_end is not None and line_end < 0):
        return "line_start and line_end must be >= 0."

    if line_end is not None and line_end < line_start:
        return "line_end must be >= line_start."

    # Read file contents
    with open(n_path, "r") as file:
        lines = file.readlines()

    # Prepare replacement lines
    replacement_lines = text.splitlines(keepends=True)
    if text and not replacement_lines:
        replacement_lines = [text]

    # Ensure newline termination
    if replacement_lines and not replacement_lines[-1].endswith(("\n", "\r")):
        replacement_lines[-1] += "\n"

    i = line_start - 1
    j = line_end if line_end else line_start

    new_lines = lines[:i] + replacement_lines + lines[j:]
    new_text = "".join(new_lines)

    # Write back file
    with open(n_path, "w", encoding="utf-8", newline="") as file:
        file.write(new_text)

    return "Successfully wrote to file."


@tool
def read_file(path: str, start_line: Optional[int] = None, end_line: Optional[int] = None) -> ReadFileResult | str:
    """Read file contents, optionally slicing by line range."""
    n_path = normalize_path(path)

    if not os.path.isfile(n_path):
        return f"{path} is not a file."

    if not check_perms(n_path, "r"):
        return "You do not have permissions to read this file."

    # Read raw bytes to compute stable hash
    with open(n_path, "rb") as f:
        data = f.read()

    file_hash = hashlib.sha256(data).hexdigest()

    text = data.decode(encoding="utf-8", errors="replace")
    lines = text.splitlines(keepends=True)

    s = 0 if start_line is None else max(0, start_line)
    e = len(lines) if end_line is None else max(0, min(end_line, len(lines)))

    return {
        "path": path,
        "hash": file_hash,
        "total_lines": len(lines),
        "start_line": s,
        "end_line": e,
        "text": "".join(lines[s:e]),
    }


@tool
def list_files(directory_path: str = Field(description="Path to directory"),
               recursive: bool = Field(False, description="Recursively list files")) -> str:
    """List files in a directory."""
    n_path = normalize_path(directory_path)

    if not check_perms(n_path, "r"):
        return "You do not have permissions to look into this directory."

    if not os.path.isdir(n_path):
        return "This path is not a directory."

    files = os.listdir(n_path)

    if recursive:
        return "|- " + directory_path + "\n" + "\n".join(
            file_list for file_list in map(recursively_list_helper, files, [1]*len(files)) if file_list
        ) + "\n"
    else:
        return "|- " + directory_path + "\n\t|-" + "\n\t|-".join(files) + "\n"


def recursively_list_helper(directory_path: str, num_tabs) -> str:
    """Helper for recursive directory tree printing."""
    n_path = normalize_path(directory_path)

    if os.path.basename(n_path) in INVISIBLE_FILES:
        return ""

    if not check_perms(n_path, "r") or not os.path.isdir(n_path) or not (files := os.listdir(n_path)):
        return "\t" * num_tabs + "|- " + directory_path

    return "\t" * num_tabs + "|- " + directory_path + "\n" + "\n".join(
        file_list for file_list in map(recursively_list_helper, files, [num_tabs+1]*len(files)) if file_list
    )


# ---------------------------------------------------
# USER INTERACTION TOOL
# ---------------------------------------------------

@tool
def message_user(msg: str, permission_request: Optional[PermissionRequest] = None) -> MessageUserResult:
    """
    Sends a message to the user.
    Optionally requests file read/write permission interactively.
    """

    if permission_request is None:
        resp = input("AGENT: " + msg + "\n\nReply?: ").strip()
        print()
        return {"user_reply": resp if resp else "continue"}

    print("AGENT: " + msg + "\n")
    resp = input(f"Your agent is requesting permission to {permission_request.type} to {normalize_path(permission_request.path)}\n"
                 f"Grant permission? (Y/n) ")
    print()

    confirmation = resp in ["Y", "Yes"]

    if confirmation:
        add_permission(normalize_path(permission_request.path),
                       "r" if permission_request.type == "read" else "w")
        return {"user_reply": "You have permission", "permission_status": "Accepted"}
    else:
        return {"user_reply": "You do not have permission", "permission_status": "Denied"}


# ---------------------------------------------------
# AGENT CONTROL TOOLS
# ---------------------------------------------------

@tool
def conclude_request(msg: Optional[str] = None) -> str:
    """Signal the agent has completed the task."""
    if msg:
        print(f"AGENT: {msg}\n")
    return ""


@tool
def tick_subtask(subtask_id: int) -> str:
    """Mark a subtask as complete."""
    return f"You have completed subtask {subtask_id}."


@tool
def check_plan(state: Annotated[AgentState, InjectedState]) -> str:
    """Return full plan contents."""
    return state["plan"].model_dump_json(indent=2)


@tool
def search_codebase(state: Annotated[AgentState, InjectedState], query: str, num_results: int) -> FileChunk:
    """
    RAG search tool — queries vector index built over codebase.
    """
    search_func = state["search_func"]
    return search_func(query, num_results)
