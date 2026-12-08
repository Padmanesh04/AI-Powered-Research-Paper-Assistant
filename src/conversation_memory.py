from collections import deque


class ConversationMemory:
    def __init__(self, max_turns=5):
        self.max_turns = max_turns
        self.history = deque(maxlen=max_turns)

    def add_message(self, question, answer):
        self.history.append({
            "question": question,
            "answer": answer
        })

    def get_history(self):
        return list(self.history)

    def get_formatted_history(self):
        formatted_history = ""
        for conversation in self.history:
            formatted_history += (
                f"User: {conversation['question']}\n"
            )
            formatted_history += (
                f"Assistant: {conversation['answer']}\n\n"
            )
        return formatted_history

    def clear_memory(self):
        self.history.clear()

    def get_message_count(self):
        return len(self.history)
