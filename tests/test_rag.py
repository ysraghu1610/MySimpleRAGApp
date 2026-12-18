import unittest
from unittest.mock import Mock, patch

from rag import (
    assess_interview_answer,
    assess_resume_ats,
    build_search_queries,
    generate_interview_questions,
    normalize_job,
    rank_jobs,
    search_jobs,
)


class RagHelpersTests(unittest.TestCase):
    def test_assess_resume_ats_bounds_score_and_returns_explanations(self):
        class FakeCompletions:
            def create(self, **kwargs):
                class Response:
                    choices = [
                        type(
                            "Choice",
                            (),
                            {
                                "message": type(
                                    "Message",
                                    (),
                                    {
                                        "content": (
                                            '{"ats_score":125,"strengths":["Clear work history"],'
                                            '"improvements":["Add measurable accomplishments"]}'
                                        )
                                    },
                                )()
                            },
                        )()
                    ]
                return Response()

        client = type("Client", (), {"chat": type("Chat", (), {"completions": FakeCompletions()})})()
        assessed = assess_resume_ats(client, "test-model", "Python SQL resume")

        self.assertEqual(assessed["ats_score"], 100)
        self.assertEqual(assessed["ats_strengths"], ["Clear work history"])
        self.assertEqual(assessed["ats_improvements"], ["Add measurable accomplishments"])

    def test_generate_interview_questions_uses_resume_and_requested_options(self):
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            Mock(
                message=Mock(
                    content='{"questions":["Describe your Python project.","How did you use SQL?"]}'
                )
            )
        ]

        questions = generate_interview_questions(
            client,
            "test-model",
            "Built a Python project and used SQL.",
            2,
            "Hard",
            "Focus on the Python project",
        )

        self.assertEqual(questions, ["Describe your Python project.", "How did you use SQL?"])
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertIn("Built a Python project and used SQL.", request["messages"][1]["content"])
        self.assertIn('"question_count": 2', request["messages"][1]["content"])
        self.assertIn('"difficulty": "Hard"', request["messages"][1]["content"])
        self.assertIn('"additional_focus": "Focus on the Python project"', request["messages"][1]["content"])

    def test_generate_interview_questions_rejects_count_over_10(self):
        client = Mock()

        with self.assertRaisesRegex(ValueError, "between 1 and 10"):
            generate_interview_questions(client, "test-model", "resume", 11, "Easy")

        client.chat.completions.create.assert_not_called()

    def test_generate_interview_questions_rejects_wrong_number_of_questions(self):
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            Mock(message=Mock(content='{"questions":["Only one"]}'))
        ]

        with self.assertRaisesRegex(ValueError, "exactly 2"):
            generate_interview_questions(client, "test-model", "resume", 2, "Easy")

    def test_assess_interview_answer_returns_rating_and_feedback(self):
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            Mock(
                message=Mock(
                    content=(
                        '{"rating":4,"feedback":"Clear example.",'
                        '"improvement":"Explain the outcome."}'
                    )
                )
            )
        ]

        assessment = assess_interview_answer(
            client,
            "test-model",
            "Built a reporting dashboard.",
            "Describe the dashboard.",
            "I built a dashboard for reporting.",
        )

        self.assertEqual(
            assessment,
            {
                "rating": 4,
                "feedback": "Clear example.",
                "improvement": "Explain the outcome.",
            },
        )
        self.assertIn("Built a reporting dashboard.", client.chat.completions.create.call_args.kwargs["messages"][1]["content"])

    def test_assess_interview_answer_rejects_rating_outside_one_to_five(self):
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            Mock(message=Mock(content='{"rating":6,"feedback":"Good answer."}'))
        ]

        with self.assertRaisesRegex(ValueError, "invalid interview rating"):
            assess_interview_answer(client, "test-model", "resume", "question", "answer")

    def test_build_search_queries_uses_roles_and_skills(self):
        profile = {
            "target_roles": ["Data Analyst", "BI Analyst"],
            "skills": ["SQL", "Python", "SQL"],
        }
        self.assertEqual(
            build_search_queries(profile),
            ["Data Analyst SQL Python", "BI Analyst SQL Python"],
        )

    def test_normalize_job_preserves_application_link(self):
        job = normalize_job(
            {
                "title": "Data Analyst",
                "company_name": "Example Co",
                "location": "Remote",
                "apply_options": [{"title": "Indeed", "link": "https://example.test/apply"}],
            }
        )
        self.assertEqual(job["url"], "https://example.test/apply")
        self.assertEqual(job["source"], "Indeed")

    @patch("rag.requests.get")
    def test_search_jobs_reports_unauthorized_without_exposing_api_key(self, mock_get):
        mock_get.return_value = Mock(status_code=401)

        with self.assertRaisesRegex(ValueError, "SerpApi rejected the API key") as error:
            search_jobs(["Engineer"], "Remote", "test-secret-key")

        self.assertIn("verify", str(error.exception).lower())
        self.assertNotIn("test-secret-key", str(error.exception))

    @patch("rag.requests.get")
    def test_search_jobs_uses_serpapi_endpoint_for_repeated_searches(self, mock_get):
        response = Mock(status_code=200)
        response.json.return_value = {
            "jobs_results": [
                {"title": "Engineer", "company_name": "Example Co", "location": "Remote"}
            ]
        }
        mock_get.return_value = response

        first_search = search_jobs(["Engineer"], "Remote", "test-key")
        second_search = search_jobs(["Analyst"], "Toronto", "test-key")

        self.assertEqual(len(first_search), 1)
        self.assertEqual(len(second_search), 1)
        self.assertEqual(mock_get.call_count, 2)
        self.assertTrue(
            all(call.args[0] == "https://serpapi.com/search" for call in mock_get.call_args_list)
        )
        self.assertTrue(
            all(call.kwargs["params"]["engine"] == "google_jobs" for call in mock_get.call_args_list)
        )

    @patch("rag.requests.get")
    def test_search_jobs_reports_bad_request_detail_without_exposing_api_key(self, mock_get):
        response = Mock(status_code=400)
        response.json.return_value = {"error": "Invalid key: test-secret-key"}
        mock_get.return_value = response

        with self.assertRaisesRegex(ValueError, r"HTTP 400\): Invalid key: \[redacted\]") as error:
            search_jobs(["Engineer"], "", "test-secret-key")

        self.assertNotIn("test-secret-key", str(error.exception))
        self.assertNotIn("location", mock_get.call_args.kwargs["params"])

    @patch("rag.requests.get")
    def test_search_jobs_continues_after_google_returns_no_results(self, mock_get):
        empty_response = Mock(status_code=200)
        empty_response.json.return_value = {
            "search_information": {"jobs_results_state": "Fully empty"},
            "error": "Google hasn't returned any results for this query.",
        }
        results_response = Mock(status_code=200)
        results_response.json.return_value = {
            "jobs_results": [
                {"title": "Engineer", "company_name": "Example Co", "location": "Bangalore"}
            ]
        }
        mock_get.side_effect = [empty_response, results_response]

        jobs = search_jobs(["very specific query", "broader query"], "Bangalore", "test-key")

        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["title"], "Engineer")
        self.assertEqual(mock_get.call_count, 2)

    def test_rank_jobs_combines_similarity_skills_and_location(self):
        profile = {"skills": ["python"], "location": "Remote"}
        jobs = [
            {"title": "Analyst", "description": "Python role", "location": "Remote"},
            {"title": "Developer", "description": "Go role", "location": "New York"},
        ]
        ranked = rank_jobs(profile, jobs, [[1.0, 0.0], [0.8, 0.2], [0.7, 0.7]])
        self.assertEqual(ranked[0]["title"], "Analyst")
        self.assertEqual(ranked[0]["matching_skills"], ["python"])
        self.assertGreater(ranked[0]["match_score"], ranked[1]["match_score"])

    def test_rank_jobs_rejects_mismatched_embedding_count(self):
        with self.assertRaises(ValueError):
            rank_jobs({}, [], [])

    def test_rank_jobs_accounts_for_stated_experience_requirements(self):
        profile = {"skills": [], "location": "", "years_experience": 2}
        jobs = [
            {"title": "Engineer", "description": "Requires 5+ years of experience", "location": "Remote"},
            {"title": "Engineer", "description": "Requires 2+ years of experience", "location": "Remote"},
        ]
        ranked = rank_jobs(profile, jobs, [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        self.assertEqual(ranked[0]["description"], "Requires 2+ years of experience")


if __name__ == "__main__":
    unittest.main()
