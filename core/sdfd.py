import os
import whisper
import requests

from dotenv import load_dotenv
from pydub import AudioSegment

# Load environment variables
load_dotenv()

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()

SARVAM_URL = "https://api.sarvam.ai/speech-to-text"

SARVAM_MODEL = "saaras:v4"

# Maximum piece duration
SARVAM_PIECE_SECONDS = 25

_model = None


# --------------------------------------------------
# WHISPER MODEL
# --------------------------------------------------

def load_model():

    global _model

    if _model is None:

        print(f"Loading Whisper model: {WHISPER_MODEL} ...")

        _model = whisper.load_model(WHISPER_MODEL)

        print("Whisper model loaded.")

    return _model


# --------------------------------------------------
# WHISPER TRANSCRIPTION
# --------------------------------------------------

def transcribe_chunk_whisper(chunk_path: str) -> str:

    model = load_model()

    result = model.transcribe(
        chunk_path,
        task="transcribe"
    )

    return result["text"].strip()


# --------------------------------------------------
# SARVAM API REQUEST
# --------------------------------------------------

def _send_to_sarvam(
    piece_path: str,
    language_code: str,
    mode: str
) -> str:

    if not SARVAM_API_KEY:

        raise RuntimeError(
            "SARVAM_API_KEY is missing. Check your .env file."
        )

    headers = {
        "api-subscription-key": SARVAM_API_KEY
    }

    with open(piece_path, "rb") as f:

        files = {
            "file": (
                os.path.basename(piece_path),
                f,
                "audio/wav"
            )
        }

        data = {
            "model": SARVAM_MODEL,
            "language_code": language_code,
            "mode": mode
        }

        response = requests.post(
            SARVAM_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120
        )

    if not response.ok:

        print(f"\nSarvam API Error: {response.status_code}")
        print(response.text)

        response.raise_for_status()

    result = response.json()

    return result.get("transcript", "").strip()


# --------------------------------------------------
# SARVAM TRANSCRIPTION / TRANSLATION
# --------------------------------------------------

def transcribe_chunk_sarvam(
    chunk_path: str,
    language_code: str = "ta-IN",
    mode: str = "translate"
) -> str:

    if not SARVAM_API_KEY:

        raise RuntimeError(
            "SARVAM_API_KEY is not set in environment / .env"
        )

    audio = AudioSegment.from_file(chunk_path)

    piece_ms = SARVAM_PIECE_SECONDS * 1000

    total_pieces = (
        len(audio) + piece_ms - 1
    ) // piece_ms

    full_text = []

    for i, start in enumerate(range(0, len(audio), piece_ms)):

        piece = audio[start:start + piece_ms]

        piece_path = f"{chunk_path}_sv_{i}.wav"

        piece.export(piece_path, format="wav")

        try:

            print(
                f"  → Sarvam piece {i + 1}/{total_pieces} ..."
            )

            text = _send_to_sarvam(
                piece_path,
                language_code=language_code,
                mode=mode
            )

            if text:
                full_text.append(text)

        finally:

            if os.path.exists(piece_path):
                os.remove(piece_path)

    return " ".join(full_text).strip()


# --------------------------------------------------
# LANGUAGE ROUTING
# --------------------------------------------------

def transcribe_chunk(
    chunk_path: str,
    language: str = "english"
) -> str:

    language = language.lower().strip()

    # Tamil → English
    if language in ["tamil", "ta", "ta-in"]:

        print("Translating Tamil audio into English...")

        return transcribe_chunk_sarvam(
            chunk_path,
            language_code="ta-IN",
            mode="translate"
        )

    # Hindi → English
    if language in ["hindi", "hi", "hi-in"]:

        print("Translating Hindi audio into English...")

        return transcribe_chunk_sarvam(
            chunk_path,
            language_code="hi-IN",
            mode="translate"
        )

    # Hinglish → English
    if language == "hinglish":

        print("Translating Hinglish audio into English...")

        return transcribe_chunk_sarvam(
            chunk_path,
            language_code="unknown",
            mode="translate"
        )

    # English → English
    print("Transcribing English audio using Whisper...")

    return transcribe_chunk_whisper(chunk_path)


# --------------------------------------------------
# TRANSCRIBE ALL AUDIO CHUNKS
# --------------------------------------------------

def transcribe_all(
    chunks: list,
    language: str = "english"
) -> str:

    language = language.lower().strip()

    if language in [
        "tamil", "ta", "ta-in",
        "hindi", "hi", "hi-in",
        "hinglish"
    ]:

        engine = "Sarvam AI"

    else:

        engine = "Whisper"

    print(f"\nUsing {engine} for transcription.")

    full_transcript = []

    for i, chunk in enumerate(chunks):

        print(
            f"\nTranscribing chunk {i + 1}/{len(chunks)}..."
        )

        text = transcribe_chunk(
            chunk,
            language=language
        )

        if text:
            full_transcript.append(text)

    print("\nTranscription complete.")

    return " ".join(full_transcript).strip()
