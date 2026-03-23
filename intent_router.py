def detect_intent(user_input):
    text = user_input.lower()

    if any(word in text for word in ["delete", "remove"]):
        return "delete_file"

    if any(word in text for word in ["create", "make file", "new file"]):
        return "create_file"

    if any(word in text for word in ["open", "read file"]):
        return "open_file"

    if any(word in text for word in ["summarize", "summary", "summarise", "explain"]):
        return "file_summary"

    return "chat"