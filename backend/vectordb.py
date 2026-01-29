import faiss

# ------------------------------------------------------------------------------
# vectordb.py
#
# Contains all functionalities needed for managing vector database processes.
# We will use "Faiss" due to its fast and simplistic nature, good for guaranteeing
# a quick response from the assistant.
# ------------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Creates the index that represent the embeddings' vectors.
# --------------------------------------------------------------------------
def createIndex(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index