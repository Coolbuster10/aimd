"""What Unsloth's own settings say. Only ever read."""
import contextlib
import json
import os
import sqlite3

DATABASE = "~/.unsloth/studio/studio.db"


def read(query):
    """The first column of every row. OSError if Unsloth's settings cannot be read."""
    path = os.path.realpath(os.path.expanduser(DATABASE))
    # Recent changes can still be in the file next to it. If there are none, "immutable" makes sure that not even a lock file is written.
    log = path + "-wal"
    how = "mode=ro" if os.path.exists(log) and os.path.getsize(log) else "immutable=1"
    try:
        with contextlib.closing(sqlite3.connect(f"file:{path}?{how}", uri=True)) as database:
            return [row[0] for row in database.execute(query)]
    except sqlite3.Error as error:
        raise OSError(f"cannot read Unsloth's settings ({error})") from None


def llama_folder():
    """The custom llama.cpp folder that is chosen in Unsloth, or None."""
    rows = read("SELECT value_json FROM app_settings WHERE key = 'custom_llama_cpp_path'")
    try:
        value = json.loads(rows[0]) if rows else None
    except (ValueError, TypeError) as error:
        raise OSError(f"cannot read Unsloth's settings ({error})") from None
    return value if isinstance(value, str) and value else None


def model_folders():
    """The model folders added in Unsloth that are there."""
    return [path for path in read("SELECT path FROM scan_folders ORDER BY id") if isinstance(path, str) and os.path.isdir(path)]
