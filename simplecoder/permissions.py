import os
from typing import Literal

HOME_DIRECTORY = os.getenv("AGENT_HOME_DIRECTORY")
# Directories the agent is allowed to WRITE to
WRITE_DIRECTORIES = [HOME_DIRECTORY]

# Directories the agent is allowed to READ from
READ_DIRECTORIES = [HOME_DIRECTORY]

# Explicit path-level write bans (override directory-level permission)
FORBIDDEN_WRITES = []

# Explicit path-level read bans
FORBIDDEN_READS = []


def add_permission(path: str, mode: Literal["r", "w"]) -> None:
    """
    Grants permission to a path.

    Behavior:
    - If the path is a directory, it is added to the allowed directory list.
    - If the path was previously forbidden, that restriction is removed.

    NOTE: This only affects *directory-level* access if `path` is a directory.
          File-specific permissions are handled via the FORBIDDEN_* lists.
    """

    match mode:
        case "r":
            # Add directory to allowed read roots
            if os.path.isdir(path):
                READ_DIRECTORIES.append(path)

            # Remove explicit read ban if present
            if path in FORBIDDEN_READS:
                FORBIDDEN_READS.remove(path)

        case "w":
            # Add directory to allowed write roots
            if os.path.isdir(path):
                WRITE_DIRECTORIES.append(path)

            # Remove explicit write ban if present
            if path in FORBIDDEN_WRITES:
                FORBIDDEN_WRITES.remove(path)


def check_perms(path: str, mode: Literal["r", "w"]) -> bool:
    """
    Core permission check.

    Returns True if:
      - Path equals an allowed directory, OR
      - Path is inside an allowed directory AND not explicitly forbidden.

    Returns False otherwise.
    """

    match mode:
        case "r":
            for directory in READ_DIRECTORIES:

                # Exact directory match
                if path == directory:
                    return True

                # Check if path is inside directory and not forbidden
                if (
                    os.path.commonpath([directory, path]) and
                    len(path) > len(directory) and
                    path not in FORBIDDEN_READS
                ):
                    return True

        case "w":
            for directory in WRITE_DIRECTORIES:

                # Exact directory match
                if path == directory:
                    return True

                # Check if path is inside directory and not forbidden
                if (
                    os.path.commonpath([directory, path]) and
                    len(path) > len(directory) and
                    path not in FORBIDDEN_WRITES
                ):
                    return True

    return False


def remove_permission(path: str, mode: Literal["r", "w"]) -> None:
    """
    Explicitly forbids access to a specific path.

    This *overrides* directory-level permissions.
    Even if the directory is allowed, this path becomes blocked.
    """

    match mode:
        case "r":
            FORBIDDEN_READS.append(path)

        case "w":
            FORBIDDEN_WRITES.append(path)
