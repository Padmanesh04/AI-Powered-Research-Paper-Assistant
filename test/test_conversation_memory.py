from src.conversation_memory import ConversationMemory

memory = ConversationMemory(max_turns=3)

memory.add_message(
    "What is Artificial Intelligence?",
    "Artificial Intelligence enables machines to perform intelligent tasks.")
memory.add_message(
    "What is Machine Learning?",
    "Machine Learning is a subset of Artificial Intelligence.")
memory.add_message(
    "What is Deep Learning?",
    "Deep Learning uses multiple neural network layers.")

print("\nCONVERSATION HISTORY\n")
print(memory.get_formatted_history())
print("\nMESSAGE COUNT:")
print(memory.get_message_count())

print("\nADDING ANOTHER MESSAGE\n")
memory.add_message(
    "What is NLP?",
    "NLP enables computers to understand human language.")
print(memory.get_formatted_history())

print("\nMESSAGE COUNT AFTER ADD:")
print(memory.get_message_count())

print("\nCLEARING MEMORY\n")
memory.clear_memory()
print("MESSAGE COUNT AFTER CLEAR:")
print(memory.get_message_count())
