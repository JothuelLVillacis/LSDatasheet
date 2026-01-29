from transformers import pipeline
import torch

# ------------------------------------------------------------------------------
# llm_handler.py
#
# It's the logic that the assistant will utilize in order to answer user queries.
# It has been tought to answer in a specific manner, and also remembers previous 
# user and assistant messages.
# ------------------------------------------------------------------------------

# We load a more robust model if the user has access to a GPU device
device = 0 if torch.cuda.is_available() else -1
generator = pipeline("text2text-generation", model="google/flan-t5-base", device=device)

# --------------------------------------------------------------------------
# Returns the answer to the current query. Applies behaviour to the model.
# --------------------------------------------------------------------------
def answerQuestion(doc_context: str, question: str, chat_history: str = "") -> str:
    
    # Add chat history to prompt only if available
    history_section = f"\n\nConversation history:\n{chat_history}" if chat_history else ""
    
    # Prompt that tells the model how to respond. It also gives it the necessary context to answer.
    prompt = (
        f"You are a helpful assistant. Use the document context and optionally the conversation history "
        f"to answer user questions professionally and accurately."
        f"\n\nDocument context:\n{doc_context}"
        f"{history_section}"
        f"\n\nUser question:\n{question}"
        f"\n\nAnswer:"
    )

    # Give a simple answer following the previous prompt
    try:
        result = generator(prompt, max_length=300, do_sample=False)[0]
        answer = result["generated_text"].strip()
        return answer
    except Exception as e:
        print(f"Error generating answer: {e}")
        return "Sorry, I couldn't generate an answer at the moment."
