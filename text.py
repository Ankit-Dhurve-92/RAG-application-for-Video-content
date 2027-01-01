
import os
from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import process_input
from core.transcriber import transcribe_all

# YouTube video URL
source = "https://www.youtube.com/watch?v=kUBTjJehO34"

# Supported: tamil, hindi, hinglish, english
language = "Hinglish"  # Set the language of the audio source

# Process audio into chunks
chunks = process_input(source)

# Translate Tamil speech into English
transcript = transcribe_all(
    chunks,
    language=language
)

print("\n== English Translation of Tamil Audio ==\n")
print(transcript)