import unittest
from unittest.mock import patch

from app.ingestion.chunker import chunk_file, get_chunk_settings
from app.ingestion.symbol_extractor import extract_symbols


class ChunkerTests(unittest.TestCase):
    def test_prefers_function_chunks_and_keeps_top_level_code(self):
        source = "import math\n\ndef first():\n    return 1\n\nVALUE = 2\n\ndef second():\n    return VALUE\n"
        extraction = extract_symbols("src/sample.py", source)
        chunks = chunk_file("src/sample.py", source, extraction, max_lines=20, overlap_lines=0)
        functions = [chunk for chunk in chunks if chunk.symbol_type == "function"]
        top_level = [chunk for chunk in chunks if chunk.symbol_type == "module"]
        self.assertEqual({chunk.symbol_name for chunk in functions}, {"first", "second"})
        top_level_text = "\n".join(chunk.content for chunk in top_level)
        self.assertIn("import math", top_level_text)
        self.assertIn("VALUE = 2", top_level_text)
        self.assertTrue(all(chunk.content.strip() for chunk in chunks))

    def test_large_classes_are_split_into_methods_and_class_sections(self):
        source = "class Box:\n    value = 0\n" + "    # pad\n" * 5 + "    def open(self):\n        return 1\n" + "    # pad\n" * 5 + "    def close(self):\n        return 0\n"
        extraction = extract_symbols("src/box.py", source)
        chunks = chunk_file("src/box.py", source, extraction, max_lines=8, overlap_lines=0)
        method_names = {chunk.symbol_name for chunk in chunks if chunk.symbol_type == "method"}
        self.assertEqual(method_names, {"open", "close"})
        self.assertTrue(any(chunk.symbol_type == "class" for chunk in chunks))
        self.assertNotIn("def open", next(chunk.content for chunk in chunks if chunk.symbol_name == "close"))

    def test_markdown_splits_by_heading_and_keeps_line_numbers(self):
        source = "# One\nintro\n\n## Two\nbody\n"
        chunks = chunk_file("README.md", source, extract_symbols("README.md", source), 20, 0)
        self.assertEqual([chunk.symbol_name for chunk in chunks], ["One", "Two"])
        self.assertEqual(chunks[0].start_line, 1)
        self.assertEqual(chunks[1].start_line, 4)

    def test_mdx_uses_heading_aware_fallback_chunking(self):
        source = "# Intro\nSome text.\n\n## Setup\nInstall it."
        chunks = chunk_file("docs/guide.mdx", source, extract_symbols("docs/guide.mdx", source), 20, 0)
        self.assertEqual([chunk.symbol_name for chunk in chunks], ["Intro", "Setup"])
        self.assertTrue(all(chunk.content.strip() for chunk in chunks))

    def test_json_fallback_keeps_json_language_and_source_lines(self):
        source = '{\n  "name": "DeveloperPilot",\n  "enabled": true\n}'
        chunks = chunk_file("config/settings.json", source, extract_symbols("config/settings.json", source), 20, 0)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].language, "json")
        self.assertEqual(chunks[0].start_line, 1)
        self.assertEqual(chunks[0].end_line, 4)

    def test_fallback_splits_unknown_or_unparseable_files_without_dropping_lines(self):
        source = "alpha\nbeta\ngamma\ndelta\nepsilon"
        extraction = extract_symbols("data.txt", source)
        chunks = chunk_file("data.txt", source, extraction, max_lines=2, overlap_lines=0)
        self.assertEqual([chunk.content for chunk in chunks], ["alpha\nbeta", "gamma\ndelta", "epsilon"])
        self.assertEqual(chunks[0].start_line, 1)
        self.assertEqual(chunks[-1].end_line, 5)

    def test_chunk_size_and_overlap_are_environment_configurable(self):
        with patch.dict("os.environ", {
            "REPOSITORY_CHUNK_MAX_LINES": "120",
            "REPOSITORY_CHUNK_OVERLAP_LINES": "12",
        }):
            self.assertEqual(get_chunk_settings(), (120, 12))


if __name__ == "__main__":
    unittest.main()
