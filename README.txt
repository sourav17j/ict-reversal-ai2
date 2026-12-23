ICT REVERSAL DETECTOR — GEMINI MODEL FAILOVER (v1.1.0)

WHAT CHANGED
- Keeps the existing Google Gemini Developer API and OpenCV + ICT logic.
- Tries the primary model first (default: gemini-3.8-flash).
- If that model ultimately fails with an overload/server/quota/model-not-found
  error, tries the configured backup Gemini models in order.
- Default backups: gemini-3.5-flash, gemini-3.5-flash-lite.
- Displays which model completed the analysis and records it in the JSON report.
- Clears a previous result before a new analysis; failed requests do not create
  a BUY/SELL signal.
- No OpenAI API, paid-provider fallback, or automatic billing switch is added.

INSTALL
1. Extract this ZIP.
2. Replace the app.py in your GitHub repository with app.py from this ZIP.
3. Keep your existing requirements.txt and other project files unchanged.
4. Keep GEMINI_API_KEY in Streamlit Cloud → App → Settings → Secrets.
5. Commit/push to GitHub and wait for Streamlit Community Cloud to redeploy.
6. In the app's Configuration sidebar, review primary and backup model IDs.

OPTIONAL STREAMLIT SECRETS
GEMINI_API_KEY = "YOUR_EXISTING_KEY"
GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_FALLBACK_MODELS = "gemini-3.5-flash,gemini-3.5-flash-lite"

NOTES
- These model IDs are listed in Google's current model catalog, but model access
  and free-tier quota vary by Google AI Studio project, region, account, and time.
  A backup is not guaranteed to be enabled or free for your project.
- The Google Gen AI SDK applies transient-error retries; after that call fails,
  this app advances to the next configured model.
- If every model fails, the app displays an error and produces no signal.
- Never publish your API key or commit it to GitHub.
