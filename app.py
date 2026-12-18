import os

import streamlit as st
from docx.opc.exceptions import PackageNotFoundError
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pypdf.errors import PdfReadError

from rag import (
    assess_interview_answer,
    assess_resume_ats,
    extract_profile,
    extract_resume_text,
    generate_interview_questions,
)

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def get_openai_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        return api_key
    try:
        return str(st.secrets["OPENAI_API_KEY"]).strip()
    except (KeyError, FileNotFoundError):
        return ""


st.set_page_config(page_title="Resume Analyzer", page_icon="📄", layout="wide")
st.title("Resume Analyzer")
st.write("Upload a resume to extract a candidate profile and assess its general ATS readiness.")

server_api_key = get_openai_api_key()
with st.sidebar:
    st.subheader("OpenAI API key")
    use_own_api_key = st.checkbox("Use my own OpenAI API key")
    if use_own_api_key:
        openai_api_key = st.text_input(
            "Your OpenAI API key",
            type="password",
            key="own_openai_api_key",
        ).strip()
        st.caption("Used for this session's OpenAI requests and not saved to disk.")
    else:
        openai_api_key = server_api_key
        if server_api_key:
            st.caption("Using the app's configured API key.")
        else:
            st.caption("No app key is configured. Select the option above to enter your own.")

uploaded_file = st.file_uploader("Resume", type=["pdf", "docx", "txt"])
if st.button("Analyze resume", type="primary", disabled=uploaded_file is None):
    if not openai_api_key.strip():
        st.error(
            "Enter your own API key in the sidebar or configure OPENAI_API_KEY in the server "
            "environment or Streamlit secrets."
        )
    else:
        try:
            resume_text = extract_resume_text(uploaded_file.name, uploaded_file.getvalue())
            client = OpenAI(api_key=openai_api_key.strip())
            profile = extract_profile(client, OPENAI_MODEL, resume_text)
            ats_assessment = assess_resume_ats(client, OPENAI_MODEL, resume_text)
            st.session_state["resume_profile"] = profile
            st.session_state["resume_text"] = resume_text
            st.session_state["resume_ats_assessment"] = ats_assessment
            for key in (
                "interview_questions",
                "interview_answers",
                "interview_current_index",
                "interview_difficulty",
            ):
                st.session_state.pop(key, None)
            st.success("Resume analyzed. Review the extracted profile and ATS assessment.")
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

    st.subheader("Resume-based interview practice")
    st.caption(
        "Questions stay grounded in the uploaded resume; your focus notes only guide which "
        "resume details to emphasize."
    )
    question_count = st.number_input(
        "Number of questions",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
    )
    difficulty = st.select_slider(
        "Difficulty",
        options=["Easy", "Medium", "Hard"],
        value="Medium",
    )
    additional_focus = st.text_area(
        "Additional interview focus (optional)",
        max_chars=1000,
        placeholder="e.g. Focus on the project where I used Python and SQL.",
        help="This can prioritize resume topics, but cannot add facts that are not in the resume.",
    )
    if st.button("Generate interview questions"):
        if not openai_api_key:
            st.error(
                "Enter your own API key in the sidebar or configure OPENAI_API_KEY in the "
                "server environment or Streamlit secrets."
            )
        else:
            try:
                with st.spinner("Preparing resume-based questions..."):
                    questions = generate_interview_questions(
                        OpenAI(api_key=openai_api_key),
                        OPENAI_MODEL,
                        st.session_state["resume_text"],
                        int(question_count),
                        difficulty,
                        additional_focus.strip(),
                    )
                interview_attempt = st.session_state.get("interview_attempt", 0) + 1
                st.session_state["interview_questions"] = questions
                st.session_state["interview_answers"] = []
                st.session_state["interview_current_index"] = 0
                st.session_state["interview_difficulty"] = difficulty
                st.session_state["interview_attempt"] = interview_attempt
            except (OpenAIError, ValueError) as error:
                st.error(f"Could not generate interview questions: {error}")

    interview_questions = st.session_state.get("interview_questions", [])
    interview_answers = st.session_state.get("interview_answers", [])
    interview_attempt = st.session_state.get("interview_attempt", 0)
    if interview_questions:
        st.caption(f"Difficulty: {st.session_state.get('interview_difficulty', 'Medium')}")
        for answer_index, answer_result in enumerate(interview_answers):
            with st.expander(
                f"Question {answer_index + 1} — rated {answer_result['rating']}/5",
                expanded=answer_index == len(interview_answers) - 1,
            ):
                st.write(interview_questions[answer_index])
                st.write("**Your answer**")
                st.write(answer_result["answer"])
                st.write(f"**Feedback:** {answer_result['feedback']}")
                st.write(f"**What to improve:** {answer_result['improvement']}")

        current_index = st.session_state.get("interview_current_index", 0)
        if current_index < len(interview_questions):
            st.markdown(f"**Question {current_index + 1} of {len(interview_questions)}**")
            st.write(interview_questions[current_index])
            with st.form(key=f"interview_answer_form_{interview_attempt}_{current_index}"):
                answer_text = st.text_area(
                    "Your answer",
                    height=160,
                    key=f"interview_answer_{interview_attempt}_{current_index}",
                )
                answer_submitted = st.form_submit_button("Submit answer")
            if answer_submitted:
                if not answer_text.strip():
                    st.warning("Enter an answer before continuing.")
                else:
                    try:
                        with st.spinner("Assessing your answer..."):
                            assessment = assess_interview_answer(
                                OpenAI(api_key=openai_api_key),
                                OPENAI_MODEL,
                                st.session_state["resume_text"],
                                interview_questions[current_index],
                                answer_text.strip(),
                            )
                        interview_answers.append(
                            {
                                "answer": answer_text.strip(),
                                **assessment,
                            }
                        )
                        st.session_state["interview_answers"] = interview_answers
                        st.session_state["interview_current_index"] = current_index + 1
                        st.rerun()
                    except (OpenAIError, ValueError) as error:
                        st.error(f"Could not assess your answer: {error}")
        else:
            average_rating = sum(item["rating"] for item in interview_answers) / len(interview_answers)
            st.success("Interview practice complete.")
            st.metric("Average rating", f"{average_rating:.1f}/5")
