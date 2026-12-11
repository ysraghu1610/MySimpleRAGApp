# Resume-to-Jobs RAG

A Streamlit MVP that extracts a candidate profile from a resume, retrieves current job listings, ranks them against the resume with OpenAI embeddings, performs an ATS-style assessment, and explains the strongest matches.

## How it works

1. Extract text from a PDF, DOCX, or TXT resume and use OpenAI to produce a structured profile.
2. Search Google Jobs through SerpApi using the candidate's target roles, skills, and chosen location.
3. Retrieve and rank listings by semantic similarity, matching skills, location, and stated experience requirements when available.
4. Generate one general ATS-readiness score for the resume, with strengths and suggested improvements.
5. Use OpenAI to generate concise, resume-grounded match explanations for up to 10 job results.

Google Jobs aggregates listings from multiple providers. Naukri, Indeed, and LinkedIn results and direct application links depend on what Google Jobs returns for a given search; the app does not guarantee listings from every named board.

## Setup

Requires Python 3.10 or later and API keys for [OpenAI](https://platform.openai.com/api-keys) and [SerpApi](https://serpapi.com/). You enter both keys in the app's sidebar; they are not required in `.env`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start the app:

```bash
streamlit run app.py
```

Enter your OpenAI and SerpApi keys in the password-masked sidebar fields. The keys are used for requests from the current Streamlit session and are not written to `.env` or disk. The default models are `gpt-4o-mini` and `text-embedding-3-small`; optionally override them with `OPENAI_MODEL` and `OPENAI_EMBEDDING_MODEL` in `.env`.

## Privacy and limitations

Resume text and retrieved job details are sent to OpenAI for profile extraction, embedding, and match explanations. Job searches are sent to SerpApi. API keys remain in Streamlit's session memory while the session is active; clear or close the session when finished. Do not upload sensitive information unless you are comfortable with those providers' data policies. Search results can be incomplete or out of date; verify each posting and its application link before applying.
