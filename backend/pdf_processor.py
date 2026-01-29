from langchain.text_splitter import CharacterTextSplitter
import fitz 

# ------------------------------------------------------------------------------
# pdf_processor.py
#
# Tool that divides the pdf file into chunks for later embedding.
# ------------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Uses PyMuPDF to extract all text from the pdf file.
# --------------------------------------------------------------------------
def extractText(path):
    text = ""
    with fitz.open(path) as doc:
        for page in doc:
            text += page.get_text()
    return text

# --------------------------------------------------------------------------
# Uses the CharacterTextSplitter to split the file's text into chunks.
# Values for chunk size and overlap have been chosen considering that
# common use of this assistant will be to read medium sized documents.
# --------------------------------------------------------------------------
def chunkText(text, chunk_size=500, chunk_overlap=100):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)