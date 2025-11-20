from flask import Flask, render_template, request
from urllib.parse import urlparse, parse_qs
from utils import (
    get_transcript,
    abstractive_summarization,
    extractive_summarization,
)

app = Flask(__name__)


def extract_video_id(url: str) -> str | None:
    """
    Extracts the YouTube video ID from:
    - full watch URLs
    - youtu.be short URLs
    - or a raw video ID
    """
    url = url.strip()

    # If user pasted just the ID
    if len(url) == 11 and " " not in url and "http" not in url:
        return url

    parsed = urlparse(url)

    # youtu.be/<id>
    if parsed.netloc in ("youtu.be", "www.youtu.be"):
        vid = parsed.path.lstrip("/")
        return vid or None

    # youtube.com/watch?v=<id>&...
    if parsed.netloc in ("youtube.com", "www.youtube.com", "m.youtube.com"):
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return qs["v"][0]

    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/summarize", methods=["GET"])
def summarize():
    url = request.args.get("url", "")
    max_length = int(request.args.get("max_length", 150))

    video_id = extract_video_id(url)
    print("URL from client:", url)
    print("Extracted video_id:", video_id)

    if not video_id:
        return "Invalid YouTube URL or ID", 400

    try:
        transcript = get_transcript(video_id)
    except Exception as e:
        print("Transcript error:", repr(e))
        # Friendly message to frontend
        return (
            "Could not retrieve subtitles for this video. "
            "Try another video with captions enabled.",
            404,
        )

    # Choose summarization method
    if len(transcript.split()) > 3000:
        summary = extractive_summarization(transcript)
    else:
        summary = abstractive_summarization(transcript, max_length)

    return summary, 200


if __name__ == "__main__":
    app.run(debug=True)
