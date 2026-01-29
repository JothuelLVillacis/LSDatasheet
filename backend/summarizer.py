import nltk
from nltk.tokenize import sent_tokenize
import heapq
from transformers import pipeline
from backend.utils import getDevice

# ------------------------------------------------------------------------------
# summarizer.py
#
# It is in charge of creating the initial message when the user uploads a file.
# ------------------------------------------------------------------------------

# Download punkt tokenizer
nltk.download('punkt', quiet=True)

# --------------------------------------------------------------------------
# Creates the summarization pipeline based on the available device.
# --------------------------------------------------------------------------
def getSummarizationPipeline():
    
    # Registers the type of device the user has available
    device = getDevice()

    # Choose a more powerful or leaner model based on the device
    if device == 0:
        model_name = "sshleifer/distilbart-cnn-12-6" 
    else:
        model_name = "sshleifer/distilbart-cnn-6-6"

    return pipeline("summarization", model=model_name, device=device)

# --------------------------------------------------------------------------
# Create an extractive summary that gets the main points of the file.
# This will serve as the base for the response.
# --------------------------------------------------------------------------
def extractiveSummary(text, max_sentences=5):
    text = " ".join(text.split())
    sentences = sent_tokenize(text, language='english')
    
    # Give a set score to sentences based on position. Skips short sentences.
    scored_sentences = []
    for i, sentence in enumerate(sentences):
        if len(sentence.split()) < 5:
            continue
        score = len(sentence.split()) / (i + 1)
        scored_sentences.append((score, i, sentence.strip()))
    
    # Gives greater priority to initial sentences
    top_sentences = heapq.nlargest(max_sentences, scored_sentences)
    top_sentences.sort(key=lambda x: x[1])
    
    # Gives better structure to summary.
    summary = " ".join(s[2].rstrip(".") for s in top_sentences) + "."
    return summary

# --------------------------------------------------------------------------
# Cleans up the summary to make it appear more natural.
# --------------------------------------------------------------------------
def cleanSummary(text):

    # Fixes period issues found when separating sentences
    text = text.replace(" .", ".")
    parts = [part.strip() for part in text.split(".") if part.strip()]
    
    # Adds commas and end of sentence period
    if len(parts) > 1:
        return ", ".join(parts[:-1]) + ", and " + parts[-1] + "."
    else:
        return text

abstractive_summarizer = getSummarizationPipeline()

# --------------------------------------------------------------------------
# Generates the summary as a combination of extractive and abstractive summarizations.
# --------------------------------------------------------------------------
def generateSummary(chunks, max_length=150, min_length=50):
    full_text = " ".join(chunks).replace("\n", " ").strip()

    # Extractive summarization step
    extracted_text = extractiveSummary(full_text, max_sentences=5)

    # Abstractive summarization step
    try:
        abstractive_summary = abstractive_summarizer(
            extracted_text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False
        )[0]["summary_text"]

        # Add more naturalistic behaviour to the abstractive summary
        abstractive_summary = abstractive_summary.strip()
        if abstractive_summary and not abstractive_summary[0].isupper():
            abstractive_summary = abstractive_summary[0].upper() + abstractive_summary[1:]
        if not abstractive_summary.endswith("."):
            abstractive_summary += "."

        return cleanSummary(abstractive_summary)
    except Exception as e:
        print(f"[!] Abstractive summarization failed: {e}")
        print("⚠️ Falling back to extractive summarization.")
        return cleanSummary(extracted_text)
