# ScholarshipSift — PDF RAG demo

A Retrieval-Augmented Generation (RAG) app for asking questions about scholarship and fellowship PDFs.

## Fastest deployment: Streamlit Community Cloud

This project is designed to run on Streamlit. The easiest hosted option is Streamlit Community Cloud.

### 1. Put the project on GitHub

1. Unzip the project.
2. Create a new GitHub repository, for example `scholarshipsift`.
3. Upload these files to the repository root:
   - `app.py`
   - `requirements.txt`
   - `README.md`
4. Commit and push.

### 2. Deploy it

1. Sign in at https://share.streamlit.io/ using GitHub.
2. Click **Create app**.
3. Select the `scholarshipsift` repository and branch.
4. Set the main file path to `app.py`.
5. Open **Advanced settings / Secrets** and add:

   ```toml
   GEMINI_API_KEY = "paste_your_gemini_api_key_here"
   ```

6. Click **Deploy**. Streamlit installs `requirements.txt` and launches the app.
7. Open the generated `*.streamlit.app` URL and upload your PDF files.

Do not commit your API key to GitHub. Keep it in Streamlit Secrets.

### 3. Local run

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
streamlit run app.py
```

You can provide the key locally in either way:

```bash
export GEMINI_API_KEY="your_key"
streamlit run app.py
```

Or create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your_key"
```

Do not commit `secrets.toml`.

## What the app does

1. Extracts text from uploaded PDFs page by page using PyMuPDF.
2. Splits the text into overlapping chunks.
3. Creates embeddings locally using `sentence-transformers/all-MiniLM-L6-v2`.
4. Stores vectors and source metadata in an in-memory ChromaDB collection.
5. Retrieves the most relevant chunks for a question.
6. Sends the question and retrieved passages to Gemini for a grounded answer.
7. Shows source labels and retrieved passages with PDF page numbers.

## Important deployment notes

- The first launch may take longer because the embedding model must be downloaded.
- Use text-based PDFs. Scanned/image-only PDFs are not OCR'd in this version.
- The ChromaDB index is in memory. Uploaded PDFs and the index are not a permanent database; expect to upload and index the PDFs again after the app restarts or sleeps.
- The app is a prototype, not a production-grade multi-user document service.
- Semantic retrieval only: hybrid search, reranking, OCR, persistent storage, and authentication are not included.
- Verify important scholarship dates, eligibility rules, and amounts against the original documents.
