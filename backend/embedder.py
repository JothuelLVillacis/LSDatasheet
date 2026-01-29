from sentence_transformers import SentenceTransformer

# ------------------------------------------------------------------------------
# embedder.py
#
# Contains all functionalities needed for embedding file information.
# We will use "all-MiniLM-L6-v2" for having fast embedding with good performance
# with low to medium sized tasks.
# ------------------------------------------------------------------------------

embedding_model = None

# --------------------------------------------------------------------------
# Returns a defined embedding model for encoding process.
# --------------------------------------------------------------------------
def getEmbeddingModel():
    global embedding_model
    if embedding_model is None:
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return embedding_model

# --------------------------------------------------------------------------
# Loads a model once that will be used to embed data chunks.
# --------------------------------------------------------------------------
def embedChunks(chunks):
    model = getEmbeddingModel()
    embeddings = model.encode(chunks, normalize_embeddings=True)
    return embeddings