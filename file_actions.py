import os
from file_utils import normalize_filename

BASE_DIR = os.getcwd()

def create_file(filename):
    filename = normalize_filename(filename)
    path = os.path.join(BASE_DIR, filename)

    if os.path.exists(path):
        return "File already exists."

    with open(path, "w") as f:
        f.write("")

    return f"File '{filename}' created successfully."


def delete_file(filename):
    filename = normalize_filename(filename)
    path = os.path.join(BASE_DIR, filename)

    if not os.path.exists(path):
        return "File not found."

    os.remove(path)
    return f"File '{filename}' deleted successfully."


def open_file(filename):
    filename = normalize_filename(filename)
    path = os.path.join(BASE_DIR, filename)

    if not os.path.exists(path):
        return "File not found."

    os.startfile(path)  # Windows
    return f"Opening '{filename}'."