from youtube_transcript_api import YouTubeTranscriptApi
from transformers import pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import TruncatedSVD
from nltk.tokenize import sent_tokenize
from langdetect import detect
import nltk

# Required for sentence tokenization
nltk.download('punkt')
nltk.download('punkt_tab')


def get_transcript(video_id: str) -> str:
    """
    Fetches the YouTube transcript for the given video_id
    and returns it as a single text string.
    Works with youtube-transcript-api >= 1.2.3
    """
    ytt_api = YouTubeTranscriptApi()

    # FetchedTranscript object
    fetched = ytt_api.fetch(video_id)

    # Convert to raw list of dicts, then join the 'text' fields
    raw = fetched.to_raw_data()
    transcript = " ".join(item["text"] for item in raw)

    return transcript


def abstractive_summarization(transcript, max_length):
    summarizer = pipeline("summarization")
    summary = ""

    # chunk transcript into 1000-character blocks
    for i in range(0, len(transcript), 1000):
        chunk = transcript[i: i + 1000]
        result = summarizer(chunk, max_length=max_length)[0]["summary_text"]
        summary += result + " "

    return summary.strip()


def extractive_summarization(transcript):
    sentences = sent_tokenize(transcript)

    if len(sentences) < 3:
        return transcript

    vectorizer = CountVectorizer(stop_words="english")
    X = vectorizer.fit_transform(sentences)

    svd = TruncatedSVD(n_components=1, random_state=42)
    svd.fit(X)
    components = svd.transform(X)

    ranked = sorted(
        list(enumerate(components)),
        key=lambda x: -x[1]
    )

    num_sentences = max(1, int(0.4 * len(sentences)))
    selected = sorted([idx for idx, _ in ranked[:num_sentences]])

    summary = " ".join([sentences[idx] for idx in selected])
    return summary
