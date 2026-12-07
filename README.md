# VentureForge AI — Voice + RAG

Startup Intelligence Assistant with:
- FAISS retrieval augmented generation (RAG)
- Groq GPT-OSS-120B chat responses
- English/Urdu speech input using Groq Whisper
- English/Urdu spoken responses using gTTS
- Text chat remains available

## Project structure

```text
VentureForge-Ai/
├── app.py
├── requirements.txt
├── README.md
└── vectorstore/
    ├── index.faiss
    ├── chunks.jsonl
    └── config.json
```

## Streamlit secrets

In Streamlit Cloud → App → Settings → Secrets:

```toml
GROQ_API_KEY = "YOUR_GROQ_API_KEY"
```

Never commit your real API key to GitHub.

## Deploy

1. Replace the repository's `app.py` with this version.
2. Replace `requirements.txt` with the included version.
3. Keep your existing `vectorstore` folder unchanged.
4. Commit changes to GitHub.
5. Wait for Streamlit Cloud to install dependencies and restart.
6. Allow microphone permission in your browser.
7. Record a short English or Urdu question and click **Transcribe & Ask**.
8. The answer appears as text and, when enabled, an audio player.

## Notes

- Groq Whisper handles multilingual speech transcription.
- gTTS generates English (`en`) and Urdu (`ur`) speech audio.
- Speech services require an internet connection.
- Auto detect chooses Urdu when the transcript contains Urdu-script characters; otherwise it chooses English.
- The first app startup may take time because SentenceTransformers loads the embedding model.
- Existing FAISS files are not modified by this voice upgrade.
