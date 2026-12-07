# VentureForge AI --- RAG + Voice + Diagrams

VentureForge AI is a startup-planning knowledge assistant built with
Streamlit, Groq and a prebuilt FAISS vector database.

## Features

-   **RAG question answering:** retrieves relevant passages from your
    existing FAISS knowledge base before generating an answer.
-   **Groq LLM:** defaults to `openai/gpt-oss-120b`.
-   **Automatic topic diagrams:** each completed answer includes a
    diagram (process flow, concept map, architecture, comparison,
    decision tree, or relationship diagram). Diagrams are rendered with
    Streamlit's Graphviz chart.
-   **Multilingual voice input:** record questions in English, Urdu, or
    Hindi using Groq Whisper (`whisper-large-v3-turbo`).
-   **Multilingual voice output:** read answers aloud in English, Urdu,
    or Hindi using gTTS.
-   **Text chat:** typed questions remain available.
-   **Conversation history:** previous answers, diagrams, and retrieved
    sources remain visible during the session.

## Project structure

Keep this structure in your GitHub repository:

``` text
VentureForge-Ai/
├── app.py
├── requirements.txt
├── README.md
└── vectorstore/
    ├── index.faiss
    ├── chunks.jsonl
    └── config.json
```

The `vectorstore` files are your existing knowledge base. This app reads
them; it does not rebuild or modify them.

## Requirements

The dependency versions in `requirements.txt` use compatible version
ranges. Streamlit Cloud installs them during deployment.

## Add your Groq API key

In Streamlit Community Cloud:

1.  Open your app.
2.  Open **Settings** → **Secrets**.
3.  Add:

``` toml
GROQ_API_KEY = "YOUR_GROQ_API_KEY"
```

Never place a real API key in `app.py` or commit it to GitHub.

## Deploy or update the app

1.  Open your `VentureForge-Ai` GitHub repository.
2.  Replace the existing `app.py` with the supplied updated `app.py`.
3.  Replace `requirements.txt` with the supplied updated file.
4.  Replace `README.md` with this file.
5.  Do **not** delete or replace the existing `vectorstore` folder.
6.  Commit the three file changes to GitHub.
7.  Open Streamlit Community Cloud and wait for the app to finish
    rebuilding.
8.  If the app does not restart automatically, use **Manage app** →
    **Reboot app**.

## Use voice features

1.  Open the deployed app and allow microphone permission in your
    browser.
2.  Choose **Auto detect**, **English**, **Urdu**, or **Hindi** in the
    sidebar.
3.  Record a question and select **Transcribe & Ask**.
4.  The app transcribes the recording, searches the knowledge base, and
    shows an answer with a diagram.
5.  If **Speak AI answers** is enabled, an audio player appears below
    the answer.

For typed questions, the app detects Urdu script and Hindi Devanagari
script. If you type Roman Urdu or Roman Hindi using English letters,
choose the intended language manually in the sidebar.

## Important notes

-   Whisper transcription and gTTS speech generation need an internet
    connection.
-   The first startup can take longer because the SentenceTransformers
    embedding model is downloaded or loaded.
-   The embedding model name is read from `vectorstore/config.json`.
-   The app checks that the FAISS vector count matches the rows in
    `chunks.jsonl`.
-   Diagrams are generated summaries and may simplify complex topics.
    Use the cited knowledge-base passages as the source for
    document-specific facts.
-   If a diagram cannot be rendered, the app shows its Graphviz source
    as a fallback rather than stopping the answer.
