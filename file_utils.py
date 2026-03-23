import os

BASE_DIR = os.path.dirname(__file__)

def normalize_filename(spoken):
    spoken = spoken.lower()
    spoken = spoken.replace(" dot ", ".")
    spoken = spoken.replace(" dash ", "-")
    spoken = spoken.replace(" space ", "_")
    spoken = spoken.replace(" ", "")
    return spoken

def extract_filename(command):
    command = command.lower()
    for word in ["summarize", "summary", "file","summarise"]:
        command = command.replace(word, "").strip()
    print(command)
    return command.strip()

def get_file_path(spoken_filename):
    filename = normalize_filename(spoken_filename)
    filepath = os.path.join(BASE_DIR, filename)

    print("🔎 Checking path:", filepath)

    if os.path.isfile(filepath):
        return filepath
    return None
