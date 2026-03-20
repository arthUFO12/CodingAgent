import ast
import os
import numpy as np
import hashlib
import faiss

from simplecoder.type_defs import (
    GeneralFileChunk,
    FileChunk,
    PythonFileChunk,
    FILE_CHUNK_ADAPTER,
)
from simplecoder.permissions import remove_permission

from typing import Optional
from google import genai
from pathlib import Path

# Expected embedding dimension for the model you’re using.
# NOTE: this must match what the embed API actually returns (here you hardcode 768 later).
EMBEDDING_MODEL_DIMENSION = int(os.getenv("EMBEDDING_MODEL_DIMENSION"))

# Gemini client configured to use Vertex AI (not API keys).
client = genai.Client(
    vertexai=True,
    project="starry-diode-464720-n0",
    location="us-central1",
)

class RagEmbedder:
    """
    Simple RAG embedder:
      1) Walk a directory -> chunk files into structured chunks (python-aware for .py).
      2) Embed chunks with Vertex embeddings.
      3) Build a FAISS inner-product index over normalized vectors.
      4) Persist chunks to chunks.jsonl + keep byte offsets for O(1) random access.
    """

    def __init__(
        self,
        *,
        embedding_model_name: str,
        home_dir: str,
        file_pattern: str,
        chunk_size: int,
        overlap: int,
    ):
        self.model_name = embedding_model_name
        self.home_dir = home_dir
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.file_pattern = file_pattern

        # FAISS index (cosine similarity if vectors are L2-normalized).
        self.index: faiss.IndexFlatIP | None = None

        # Byte offsets into chunks.jsonl; chunk_offsets[i] points to the start of line i.
        self.chunk_offsets: list[int] | None = None

    def create_rag_index(self):
        """
        Build the on-disk chunk store and in-memory FAISS index.
        """
        # 1) Chunk all files under home_dir (starting at '.')
        chunks = _chunk_dir(self.home_dir, ".", self.file_pattern, self.chunk_size, self.overlap)

        # 2) Write chunks to chunks.jsonl and record byte offsets per line
        self.chunk_offsets = _save_chunks(chunks, self.home_dir)

        # 3) Embed chunk texts into vectors
        chunk_embeddings = _embed_chunks(chunks, self.model_name) if len(chunks) > 0 else np.zeros((0, EMBEDDING_MODEL_DIMENSION)).astype(np.float32)

        # 4) Build an inner-product FAISS index over those vectors
        self.index = _create_index(chunk_embeddings, EMBEDDING_MODEL_DIMENSION)

    def search_index(self, query: str, k: int) -> list[FileChunk]:
        """
        Embed a query string, search FAISS for top-k similar chunks, then load those chunks
        from chunks.jsonl using stored byte offsets.
        """
        if self.index is None or self.chunk_offsets is None:
            raise Exception("You must first call create_rag_index.")

        # Embed the query to a single (1, 768) vector.
        # NOTE: For typical retrieval, the query uses a "QUERY" task type and
        # documents use a "DOCUMENT" task type. You currently use CODE_RETRIEVAL_QUERY
        # for both query & documents (see _embed_chunks). That can work, but is unusual.
        result = client.models.embed_content(
            model=self.model_name,
            contents=query,
            config=genai.types.EmbedContentConfig(
                output_dimensionality=EMBEDDING_MODEL_DIMENSION,
                task_type="CODE_RETRIEVAL_QUERY",
            ),
        )

        # Convert to contiguous float32 for FAISS; shape must be (n, d).
        embedding = np.ascontiguousarray(
            np.array(result.embeddings[0].values).reshape((1, 768)),
            dtype=np.float32,
        )

        # FAISS returns (scores, ids). ids shape is (1, k) here.
        _, ids = self.index.search(embedding, k=k)

        # Load each chunk by integer id from the jsonl store.
        chunks = list(map(self.get_chunk, ids[0]))
        return chunks

    def get_chunk(self, i: int) -> FileChunk:
        """
        Random-access read of chunk i from chunks.jsonl using a precomputed byte offset.
        """
        if not self.index or not self.chunk_offsets:
            raise Exception("You must first call create_rag_index.")

        with open(os.path.join(self.home_dir, "chunks.jsonl"), "r") as f:
            # Seek to the start of the i-th JSON line.
            f.seek(self.chunk_offsets[i])

            # Parse a single JSON line into the union type (GeneralFileChunk | PythonFileChunk).
            # FILE_CHUNK_ADAPTER is a Pydantic TypeAdapter with discriminator="kind".
            chunk = FILE_CHUNK_ADAPTER.validate_json(f.readline())

        return chunk


def _embed_chunks(chunks: list[FileChunk], embedding_model_name: str) -> np.ndarray:
    """
    Convert each chunk to a text payload, embed all payloads in a batch,
    L2-normalize, return float32 array (n_chunks, d).
    """

    def generate_text(file_chunk: FileChunk) -> str:
        """
        Add lightweight “metadata prefix” for python chunks so embeddings capture:
          - symbol name
          - node kind (function/class/method/etc.)
          - parent symbol (class name for methods)
        """
        if isinstance(file_chunk, PythonFileChunk):
            # NOTE: your original f-string had: {file_chunk.parent_symbol or ""} inside a
            # double-quoted f-string, which is a syntax error. Use '' or escape the quotes.
            parent = file_chunk.parent_symbol or ""
            return f"{file_chunk.symbol}\n{file_chunk.node_kind}\n{parent}{file_chunk.text}"
        else:
            return file_chunk.text

    # Batch request text payloads.
    requests = list(map(generate_text, chunks))

    # Embed all chunk texts in one call.
    # NOTE: Usually documents use a DOCUMENT task type (e.g., CODE_RETRIEVAL_DOCUMENT),
    # while queries use CODE_RETRIEVAL_QUERY. You use QUERY here as well.
    result = client.models.embed_content(
        model=embedding_model_name,
        contents=requests,
        config=genai.types.EmbedContentConfig(
            output_dimensionality=768,
            task_type="CODE_RETRIEVAL_QUERY",
        ),
    )

    # Convert list-of-embeddings to numpy (n, d).
    embeddings = np.array([e.values for e in result.embeddings])

    # L2 normalize so inner product ~ cosine similarity.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return (embeddings / np.maximum(norms, 1e-12)).astype(np.float32)


def _save_chunks(chunks: list[FileChunk], home_dir: str) -> list[int]:
    """
    Write all chunks as jsonlines to {home_dir}/chunks.jsonl and return list of byte offsets:
      offsets[i] = file position of line i, enabling O(1) seek-and-read for chunk i.

    NOTE: You call remove_permission(chunk_path, "r") and remove_permission(chunk_path, "w")
    after writing, which (depending on implementation) may prevent *reading* in get_chunk().
    If remove_permission truly removes read perms, get_chunk() will fail later.
    """
    chunk_offsets: list[int] = []
    chunk_path = os.path.join(home_dir, "chunks.jsonl")

    with open(chunk_path, "w") as f:
        for chunk in chunks:
            # Record current byte position before writing the next line.
            chunk_offsets.append(f.tell())
            f.write(chunk.model_dump_json() + "\n")

    # Potentially lock down the chunk store (depends on remove_permission semantics).
    remove_permission(chunk_path, "r")
    remove_permission(chunk_path, "w")

    return chunk_offsets


def _create_index(embeddings: np.ndarray, dimension: int = 768) -> faiss.IndexFlatIP:
    """
    Create an IndexFlatIP (inner product) index and add all embeddings.
    If embeddings are L2-normalized, IP corresponds to cosine similarity.
    """
    index = faiss.IndexFlatIP(dimension)
    index.add(np.ascontiguousarray(embeddings))
    return index


def _py_node_span(node: ast.AST) -> Optional[tuple[int, int]]:
    """
    Return (start_line, end_line) for an AST node if available.
    Requires Python versions / parsing that populate end_lineno.
    """
    s = getattr(node, "lineno", None)
    e = getattr(node, "end_lineno", None)
    if s is None or e is None:
        return None
    return int(s), int(e)


def _get_doc(node) -> Optional[str]:
    """
    Safely attempt to extract a docstring from an AST node.
    (Currently unused, but could be used to enrich embeddings.)
    """
    try:
        d = ast.get_docstring(node, clean=True)
        return d if d else None
    except Exception:
        return None


def _chunk_python_text(
    *,
    file_path: str,
    text: str,
    file_hash: str,
    max_lines_per_chunk: int = 300,
    subchunk_size: int = 180,
    subchunk_overlap: int = 30,
) -> list[PythonFileChunk]:
    """
    Chunk a Python file using AST structure:
      - Create a <module> header chunk (imports/constants/docstring) up to first def/class.
      - Chunk top-level functions.
      - Chunk class headers separately (class signature/docstring/class vars).
      - Chunk class methods separately.
      - If any chunk is too large (> max_lines_per_chunk), split into overlapping windows.

    This yields chunks that preserve semantic boundaries better than naive line windowing.
    """
    lines = text.splitlines(keepends=True)
    tree = ast.parse(text, filename=os.path.basename(file_path))

    chunks: list[PythonFileChunk] = []

    def slice_text(a: int, b: int) -> str:
        """
        Convert 1-indexed inclusive line span [a, b] to the actual text slice.
        """
        a = max(1, a)
        b = min(len(lines), b)
        return "".join(lines[a - 1 : b]) if a <= b else ""

    def add_chunk(symbol: str, node_kind: str, a: int, b: int, parent: str | None = None) -> None:
        """
        Add a single chunk for span [a, b]. If too large, split into subchunks.
        """
        total = b - a + 1
        if total <= max_lines_per_chunk:
            chunks.append(
                PythonFileChunk.model_validate(
                    {
                        "chunk_id": f"{file_path}:{file_hash}:{symbol}:{a}:{b}",
                        "path": file_path,
                        "start_line": a,
                        "end_line": b,
                        "text": slice_text(a, b),
                        "symbol": symbol,
                        "node_kind": node_kind,
                        "parent_symbol": parent,
                    }
                )
            )
            return

        # Split huge symbol chunk into overlapping line windows
        if subchunk_size <= subchunk_overlap:
            raise ValueError("subchunk_size must be > subchunk_overlap")

        step = subchunk_size - subchunk_overlap
        part = 0
        i = a
        while i <= b:
            j = min(i + subchunk_size - 1, b)
            chunks.append(
                PythonFileChunk.model_validate(
                    {
                        "chunk_id": f"{file_path}:{file_hash}:{symbol}:{i}:{j}:part={part}",
                        "path": file_path,
                        "start_line": i,
                        "end_line": j,
                        "text": slice_text(i, j),
                        "symbol": symbol,
                        "node_kind": node_kind,
                        "parent_symbol": parent,
                    }
                )
            )
            if j == b:
                break
            i += step
            part += 1

    # --- module header (imports, constants, docstring) ---
    # Find where the first top-level def/class begins so we can capture header-only content.
    first_def_line: int | None = None
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first_def_line = getattr(n, "lineno", None)
            break

    header_end = (first_def_line - 1) if first_def_line else len(lines)
    if header_end >= 1:
        add_chunk("<module>", "module_header", 1, header_end)

    # --- top-level funcs + classes/methods ---
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            span = _py_node_span(n)
            if span:
                a, b = span
                add_chunk(n.name, "function", a, b)

        elif isinstance(n, ast.AsyncFunctionDef):
            span = _py_node_span(n)
            if span:
                a, b = span
                add_chunk(n.name, "async_function", a, b)

        elif isinstance(n, ast.ClassDef):
            class_span = _py_node_span(n)
            if not class_span:
                continue
            class_start, class_end = class_span

            # Class header chunk: class signature + docstring + class vars up to first method.
            first_method_line: int | None = None
            for cn in n.body:
                if isinstance(cn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    first_method_line = getattr(cn, "lineno", None)
                    break

            header_end = (first_method_line - 1) if first_method_line else class_end
            if header_end >= class_start:
                add_chunk(n.name, "class_header", class_start, header_end)

            # Method chunks: one per method definition.
            for cn in n.body:
                if isinstance(cn, ast.FunctionDef):
                    span = _py_node_span(cn)
                    if span:
                        a, b = span
                        add_chunk(f"{n.name}.{cn.name}", "method", a, b, parent=n.name)
                elif isinstance(cn, ast.AsyncFunctionDef):
                    span = _py_node_span(cn)
                    if span:
                        a, b = span
                        add_chunk(f"{n.name}.{cn.name}", "async_method", a, b, parent=n.name)

    return chunks


def _chunk_dir(home_dir: str, rel_dir_path: str, file_pattern: str, chunk_size: int, overlap: int) -> list[FileChunk]:
    """
    Recursively walk the directory rooted at (home_dir / rel_dir_path) and chunk all files
    matching file_pattern.

    rel_dir_path is kept relative so chunk.path fields remain relative to home_dir.
    """
    path = os.path.abspath(os.path.join(home_dir, rel_dir_path))

    chunks: list[FileChunk] = []

    for child in os.listdir(path):
        child_relative_path = os.path.join(rel_dir_path, child)
        child_abs_path = os.path.join(path, child)

        if os.path.isfile(child_abs_path):
            chunks.extend(_chunk_file(home_dir, child_relative_path, file_pattern, chunk_size, overlap))
        else:
            chunks.extend(_chunk_dir(home_dir, child_relative_path, file_pattern, chunk_size, overlap))

    return chunks


def _chunk_file(home_dir: str, rel_file_path: str, file_pattern: str, chunk_size: int, overlap: int) -> list[FileChunk]:
    """
    Chunk a single file:
      - Skip if it doesn’t match file_pattern.
      - Skip the chunk store itself (chunks.jsonl) to avoid indexing the index.
      - Read file bytes -> hash -> decode to text.
      - If .py: AST-based chunking
      - Else: naive line-window chunking with overlap
    """
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be > overlap")

    chunks: list[FileChunk] = []

    path = os.path.abspath(os.path.join(home_dir, rel_file_path))

    # Filter to only the desired files (e.g., "**/*.py" or similar patterns).
    if not Path(path).match(file_pattern):
        return []

    # Don’t recursively index the chunk DB itself.
    if os.path.basename(path) in ["chunks.jsonl"]:
        return []

    # Read as bytes so file_hash is stable independent of decoding errors.
    with open(path, "rb") as f:
        text = f.read()

    if not text:
        return []

    # Hash of raw bytes gives stable identity even if text decoding changes.
    file_hash = hashlib.sha256(text).hexdigest()

    # Decode to text for chunking; invalid bytes become U+FFFD.
    text = text.decode("utf-8", errors="replace")

    if rel_file_path.endswith(".py"):
        # Structure-aware chunking for python.
        chunks.extend(
            _chunk_python_text(
                file_path=rel_file_path,
                text=text,
                file_hash=file_hash,
                max_lines_per_chunk=300,
                subchunk_size=180,
                subchunk_overlap=30,
            )
        )
    else:
        # Generic chunking by line windows.
        text_lines = text.splitlines(keepends=True)

        # Advance by (chunk_size - overlap) lines so consecutive chunks overlap.
        step = chunk_size - overlap

        for i in range(0, len(text_lines), step):
            j = min(i + chunk_size, len(text_lines))
            chunks.append(
                GeneralFileChunk.model_validate(
                    {
                        "chunk_id": f"{rel_file_path}:{file_hash}:{i}:{j}",
                        "path": rel_file_path,
                        "start_line": i + 1,  # convert 0-index window start to 1-indexed line numbers
                        "end_line": j,
                        "text": "".join(text_lines[i:j]),
                    }
                )
            )

    return chunks
