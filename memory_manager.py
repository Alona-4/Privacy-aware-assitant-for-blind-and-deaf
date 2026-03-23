import json
import os

MEMORY_FILE = "chat_memory.json"
MAX_QUERIES = 20   # max stored queries


# ---------------- Load ----------------
def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)
    return {"conversations": []}


# ---------------- Save ----------------
def save_memory(memory):
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)


# ---------------- Clear ----------------
def clear_memory():
    save_memory({"conversations": []})


# ---------------- Get Stored Reply ----------------
def get_from_memory(query):
    memory = load_memory()

    for item in memory["conversations"]:
        if "query" not in item:
            continue 
        if item["query"].lower().strip() == query.lower().strip():
            # Increase usage
            item["usage"] += 1

            # Move to front (most recent)
            memory["conversations"].remove(item)
            memory["conversations"].insert(0, item)

            save_memory(memory)
            return item["response"]

    return None


# ---------------- Add New Query ----------------
def add_to_memory(query, response):
    memory = load_memory()

    new_item = {
        "query": query.strip(),
        "response": response.strip(),
        "usage": 1
    }

    memory["conversations"].insert(0, new_item)

    # If memory exceeds limit → remove least used
    if len(memory["conversations"]) > MAX_QUERIES:
        # Sort by usage ascending
        memory["conversations"].sort(key=lambda x: x["usage"])
        memory["conversations"] = memory["conversations"][1:]

    save_memory(memory)
# -------- Get File Summary --------
def get_file_summary(filename):
    memory = load_memory()

    for item in memory["conversations"]:
        if (
            item.get("type") == "file_summary" and
            item.get("filename", "").lower() == filename.lower()
        ):
            item["usage"] += 1
            memory["conversations"].remove(item)
            memory["conversations"].insert(0, item)
            save_memory(memory)
            return item["response"]

    return None


# -------- Store File Summary --------
def store_file_summary(filename, summary):
    memory = load_memory()

    new_item = {
        "type": "file_summary",
        "filename": filename,
        "response": summary,
        "usage": 1
    }

    memory["conversations"].insert(0, new_item)

    if len(memory["conversations"]) > MAX_QUERIES:
        memory["conversations"].sort(key=lambda x: x["usage"])
        memory["conversations"] = memory["conversations"][1:]

    save_memory(memory)