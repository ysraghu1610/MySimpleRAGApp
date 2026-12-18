# Resume Analyzer

A Streamlit app that extracts a candidate profile from a resume and performs a general ATS-style readiness assessment.

## How it works

1. Extract text from a PDF, DOCX, or TXT resume and use OpenAI to produce a structured profile.
2. Generate one general ATS-readiness score for the resume, with strengths and suggested improvements.
3. Generate 1–10 interview questions (5 by default) based only on the resume, choose Easy, Medium, or Hard difficulty, and optionally enter resume-related focus notes. Answer questions one at a time; OpenAI provides a 1–5 rating, feedback, and one improvement suggestion after each answer. The app shows the average rating when practice is complete.

## Setup

Requires Python 3.10 or later and an [OpenAI API key](https://platform.openai.com/api-keys).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start the app:

```bash
streamlit run app.py
```

Configure `OPENAI_API_KEY` in your server environment or local `.env` file to use the app's key by default. Alternatively, users can select **Use my own OpenAI API key** in the sidebar and enter a password-masked key for their session. `OPENAI_MODEL` is optional and defaults to `gpt-4o-mini`.

For Streamlit Community Cloud, add `OPENAI_API_KEY` under **App settings > Secrets**:

```toml
OPENAI_API_KEY="your-server-api-key"
OPENAI_MODEL="gpt-4o-mini"
```

## Privacy and limitations

Resume text, optional interview focus notes, and interview answers are sent to OpenAI for profile extraction, ATS assessment, interview question generation, and answer assessment. A user's own key is held in Streamlit session memory, not written to disk, and is sent to OpenAI for requests made in that session. Never commit API keys to source control. Do not upload sensitive information unless you are comfortable with the provider's data policy.
