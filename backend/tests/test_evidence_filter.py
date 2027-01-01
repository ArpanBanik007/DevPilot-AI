import unittest
from unittest.mock import patch

from app.retrieval.evidence_filter import filter_evidence

REPO = "6b2fe5d6e626ba793f43bcc6"
COMMIT = "f32fb239c6e45ad23abd3b19cc0b4f856dab6844"


def evidence(chunk_id="a" * 64, **updates):
    item = {
        "chunk_id": chunk_id,
        "repo_id": REPO,
        "commit_id": COMMIT,
        "file_path": "backend/src/auth.py",
        "language": "python",
        "symbol_name": "check_user",
        "symbol_type": "function",
        "parent_symbol": None,
        "start_line": 4,
        "end_line": 8,
        "content": "def check_user():\n    return True",
        "retrieval_score": 0.03,
        "retrieval_sources": ["vector", "bm25"],
        "source_ranks": {"vector": 2, "bm25": 1},
        "source_scores": {"vector": 0.8, "bm25": 5.2},
        "match_type": "hybrid",
        "matched_identifiers": [],
        "matched_fields": [],
        "is_test_file": False,
        "quality_adjustments": [],
    }
    item.update(updates)
    return item


class EvidenceFilterTests(unittest.TestCase):
    def test_empty_candidates(self):
        result = filter_evidence([], REPO, COMMIT)
        self.assertEqual(result.evidence, ())
        self.assertFalse(result.integrity_error)

    def test_keeps_valid_evidence_and_retrieval_metadata_in_order(self):
        first = evidence("a" * 64)
        second = evidence("b" * 64, file_path="README.md", symbol_name="Architecture")
        result = filter_evidence([first, second], REPO, COMMIT)
        self.assertEqual([item["chunk_id"] for item in result.evidence], ["a" * 64, "b" * 64])
        self.assertEqual(result.evidence[0]["retrieval_score"], 0.03)
        self.assertEqual(result.evidence[0]["source_ranks"], {"vector": 2, "bm25": 1})

    def test_deduplicates_identical_chunk_id(self):
        item = evidence()
        result = filter_evidence([item, dict(item)], REPO, COMMIT)
        self.assertEqual(len(result.evidence), 1)
        self.assertEqual(result.rejection_counts["duplicate_chunk_id"], 1)

    def test_rejects_all_conflicting_duplicate_ids(self):
        result = filter_evidence(
            [evidence(content="first body"), evidence(content="different body")], REPO, COMMIT
        )
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.rejection_counts["conflicting_chunk_id"], 2)

    def test_removes_exact_duplicate_evidence_with_distinct_ids(self):
        first = evidence("a" * 64)
        second = evidence("b" * 64)
        result = filter_evidence([first, second], REPO, COMMIT)
        self.assertEqual([item["chunk_id"] for item in result.evidence], ["a" * 64])
        self.assertEqual(result.rejection_counts["duplicate_evidence"], 1)

    def test_preserves_legitimate_overlapping_ranges(self):
        first = evidence("a" * 64, start_line=1, end_line=6)
        second = evidence("b" * 64, start_line=4, end_line=9, content="overlapping, distinct")
        result = filter_evidence([first, second], REPO, COMMIT)
        self.assertEqual(len(result.evidence), 2)

    def test_rejects_secret_content(self):
        item = evidence(content='GITHUB_TOKEN="ghp_abcdefghijklmnopqrstuvwxyz1234567890"')
        result = filter_evidence([item], REPO, COMMIT)
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.rejection_counts["secret_detected"], 1)
        self.assertNotIn("ghp_", repr(result))

    def test_scanner_exception_fails_closed_without_exposing_error(self):
        with patch("app.retrieval.evidence_filter.contains_sensitive_content", side_effect=RuntimeError("secret body")):
            result = filter_evidence([evidence()], REPO, COMMIT)
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.rejection_counts["secret_scan_error"], 1)
        self.assertNotIn("secret body", repr(result))

    def test_rejects_missing_or_unsafe_file_path(self):
        for value in (None, "", "../outside.py", "/absolute.py", "src\\file.py"):
            with self.subTest(value=value):
                result = filter_evidence([evidence(file_path=value)], REPO, COMMIT)
                self.assertEqual(result.rejection_counts["invalid_file_path"], 1)

    def test_rejects_invalid_line_ranges_and_non_integer_values(self):
        cases = [
            ({"start_line": 0}, "invalid_line_range"),
            ({"start_line": 8, "end_line": 4}, "invalid_line_range"),
            ({"start_line": "4"}, "invalid_line_metadata"),
            ({"end_line": True}, "invalid_line_metadata"),
        ]
        for updates, reason in cases:
            with self.subTest(updates=updates):
                result = filter_evidence([evidence(**updates)], REPO, COMMIT)
                self.assertEqual(result.rejection_counts[reason], 1)

    def test_any_repository_mismatch_rejects_entire_context(self):
        result = filter_evidence([evidence(), evidence("b" * 64, repo_id="other-repo")], REPO, COMMIT)
        self.assertTrue(result.integrity_error)
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.rejection_counts["repository_scope_mismatch"], 1)

    def test_any_commit_mismatch_rejects_entire_context(self):
        result = filter_evidence([evidence(commit_id="other-commit")], REPO, COMMIT)
        self.assertTrue(result.integrity_error)
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.rejection_counts["commit_scope_mismatch"], 1)

    def test_preserves_test_and_documentation_evidence(self):
        test_item = evidence("a" * 64, file_path="backend/tests/test_auth.py", is_test_file=True,
                             match_type="exact_identifier", matched_identifiers=["check_user"])
        docs_item = evidence("b" * 64, file_path="README.md", symbol_type="section")
        result = filter_evidence([test_item, docs_item], REPO, COMMIT)
        self.assertEqual([item["chunk_id"] for item in result.evidence], ["a" * 64, "b" * 64])
        self.assertTrue(result.evidence[0]["is_test_file"])
        self.assertEqual(result.evidence[0]["matched_identifiers"], ["check_user"])


if __name__ == "__main__":
    unittest.main()
