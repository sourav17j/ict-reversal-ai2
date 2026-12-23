ICT Reversal Detector — Gemini 503 Fix

Included:
- app.py: patched version of your uploaded Streamlit application.

What changed:
- Adds up to 3 attempts for transient Gemini HTTP/API errors (429, 500, 502, 503, 504).
- Uses exponential backoff between retries.
- Shows a clearer message when Gemini remains unavailable.
- Clears any previous analysis result before a new analysis starts, so an old signal is not left on screen after a failed request.
- Preserves the existing OpenCV checks, ICT evidence gate, and report layout.

Deployment:
1. Download and extract this ZIP.
2. Replace the app.py in your GitHub repository with the included app.py.
3. Keep your existing requirements.txt and Streamlit secrets.
4. Confirm GEMINI_API_KEY is configured in Streamlit Community Cloud Secrets.
5. Commit/push the change and wait for Streamlit Cloud to redeploy.

Important:
- Retries cannot fix an exhausted quota, invalid API key, unsupported model, or a prolonged Google outage.
- No secondary model is guessed or silently selected.
- If Gemini still fails, the app displays an error and does not create a new trading signal.
