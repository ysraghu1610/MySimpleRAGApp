import os

import requests
import streamlit as st
from docx.opc.exceptions import PackageNotFoundError
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pypdf.errors import PdfReadError

from rag import (
    build_search_queries,
    explain_matches,
    assess_resume_ats,
    extract_profile,
    extract_resume_text,
    rank_jobs,
    search_jobs,
)

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

st.set_page_config(page_title="Resume Job Matcher", page_icon="💼", layout="wide")
st.title("Resume-to-Jobs RAG")
st.write("Upload a resume to find current job listings ranked by how well they match your experience.")

with st.sidebar:
    st.subheader("API credentials")
    openai_api_key = st.text_input("OpenAI API key", type="password")
    serpapi_api_key = st.text_input("SerpApi key", type="password")
    st.caption("Keys are held in this browser session only and are not written to .env or disk.")

uploaded_file = st.file_uploader("Resume", type=["pdf", "docx", "txt"])
if st.button("Analyze resume", type="primary", disabled=uploaded_file is None):
    if not openai_api_key.strip():
        st.error("Enter your OpenAI API key in the sidebar before analyzing a resume.")
    else:
        try:
            resume_text = extract_resume_text(uploaded_file.name, uploaded_file.getvalue())
            client = OpenAI(api_key=openai_api_key.strip())
            profile = extract_profile(client, OPENAI_MODEL, resume_text)
            ats_assessment = assess_resume_ats(client, OPENAI_MODEL, resume_text)
            st.session_state["resume_profile"] = profile
            st.session_state["resume_text"] = resume_text
            st.session_state["resume_ats_assessment"] = ats_assessment
            st.session_state.pop("ranked_jobs", None)
            st.session_state["search_location"] = profile.get("location", "")
            st.session_state["target_roles"] = ", ".join(profile.get("target_roles", []))
            st.success("Resume analyzed. Review the extracted profile, then search for matching jobs.")
        except (ValueError, OSError, PackageNotFoundError, PdfReadError, OpenAIError) as error:
            st.error(f"Resume analysis failed: {error}")

profile = st.session_state.get("resume_profile")
if profile:
    st.subheader("Extracted candidate profile")
    st.write(profile.get("summary") or "No summary extracted.")
    left, middle, right = st.columns(3)
    left.metric(
        "Experience",
        f"{profile['years_experience']:g} years" if profile.get("years_experience") is not None else "Not specified",
    )
    middle.write("**Skills**")
    middle.write(", ".join(profile.get("skills", [])) or "None extracted")
    right.write("**Resume location**")
    right.write(profile.get("location") or "Not specified")

    ats_assessment = st.session_state.get("resume_ats_assessment")
    if not ats_assessment and st.session_state.get("resume_text") and openai_api_key.strip():
        try:
            with st.spinner("Assessing general ATS readiness..."):
                ats_assessment = assess_resume_ats(
                    OpenAI(api_key=openai_api_key.strip()),
                    OPENAI_MODEL,
                    st.session_state["resume_text"],
                )
            st.session_state["resume_ats_assessment"] = ats_assessment
        except (OpenAIError, ValueError) as error:
            st.error(f"ATS assessment failed: {error}")
    if ats_assessment:
        st.subheader("ATS resume score")
        st.metric("Overall ATS readiness", f"{ats_assessment['ats_score']}%")
        if ats_assessment["ats_strengths"]:
            st.caption(f"Strengths: {'; '.join(ats_assessment['ats_strengths'])}")
        if ats_assessment["ats_improvements"]:
            st.caption(f"Suggested improvements: {'; '.join(ats_assessment['ats_improvements'])}")
        st.caption("General resume-readiness estimate; not a score against a specific job or ATS vendor.")
    elif not st.session_state.get("resume_text"):
        st.info("Analyze a resume to get its general ATS-readiness score.")

    search_location = st.text_input(
        "Job search location (city, region, or remote)",
        key="search_location",
        placeholder="e.g. Toronto, Canada",
    )
    target_roles = st.text_input(
        "Target job titles (comma-separated)",
        key="target_roles",
        placeholder="e.g. Data Analyst, Business Intelligence Analyst",
    )
    if st.button("Search and rank jobs"):
        if not openai_api_key.strip():
            st.error("Enter your OpenAI API key in the sidebar before searching.")
        elif not serpapi_api_key.strip():
            st.error("Enter your SerpApi key in the sidebar before searching.")
        elif not target_roles.strip() and not profile.get("skills"):
            st.error("Add at least one target job title or resume skill.")
        else:
            search_profile = {
                **profile,
                "location": search_location.strip(),
                "target_roles": [role.strip() for role in target_roles.split(",") if role.strip()],
            }
            st.session_state.pop("ranked_jobs", None)
            try:
                client = OpenAI(api_key=openai_api_key.strip())
                with st.spinner("Searching current listings and ranking matches..."):
                    queries = build_search_queries(search_profile)
                    jobs = search_jobs(queries, search_location.strip(), serpapi_api_key.strip())
                    if not jobs:
                        st.session_state["ranked_jobs"] = []
                    else:
                        profile_text = st.session_state["resume_text"][:6000]
                        job_texts = [
                            " ".join(
                                [
                                    job["title"],
                                    job["company"],
                                    job["location"],
                                    job["description"][:6000],
                                    job["details"],
                                ]
                            )
                            for job in jobs
                        ]
                        embedding_response = client.embeddings.create(
                            model=EMBEDDING_MODEL,
                            input=[profile_text, *job_texts],
                        )
                        embeddings = [
                            item.embedding
                            for item in sorted(embedding_response.data, key=lambda item: item.index)
                        ]
                        ranked = rank_jobs(search_profile, jobs, embeddings)[:10]
                        st.session_state["ranked_jobs"] = explain_matches(
                            client, OPENAI_MODEL, search_profile, ranked
                        )
                st.session_state["searched_location"] = search_location.strip()
            except requests.Timeout:
                st.error("That search took longer than expected. Please try again in a moment.")
            except (OpenAIError, requests.RequestException, ValueError) as error:
                st.error(f"Job search or ranking failed: {error}")

ranked_jobs = st.session_state.get("ranked_jobs")
if ranked_jobs is not None:
    searched_location = st.session_state.get("searched_location")
    location_label = f" near {searched_location}" if searched_location else ""
    st.subheader(f"Top job matches{location_label}")
    if not ranked_jobs:
        st.info("No listings were returned. Try a broader target title or another location.")
    for job in ranked_jobs:
        with st.container(border=True):
            st.markdown(f"### {job['title']}")
            st.write(f"**{job['company']}** · {job['location']}")
            st.metric("Job match score", f"{job['match_score']}%")
            st.caption(f"Source: {job['source']}")
            st.write(job["match_reason"])
            if job.get("matching_skills"):
                st.caption(f"Matching skills: {', '.join(job['matching_skills'])}")
            if job.get("gaps"):
                st.caption(f"Potential gaps to check: {', '.join(job['gaps'])}")
            if job.get("details"):
                st.caption(job["details"])
            if job.get("url"):
                st.link_button("View / apply", job["url"])
            elif job.get("apply_options"):
                for option in job["apply_options"]:
                    st.link_button(option["title"] or "Apply", option["link"])
            else:
                st.caption("No application link was supplied for this listing.")
