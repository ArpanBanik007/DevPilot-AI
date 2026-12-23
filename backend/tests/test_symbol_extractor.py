import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from app.ingestion.symbol_extractor import extract_symbols


class SymbolExtractorTests(unittest.TestCase):
    def test_parser_instances_are_safe_across_worker_threads(self):
        barrier = Barrier(2)

        def parse_on_worker(source: str):
            barrier.wait(timeout=10)
            return extract_symbols("worker.py", source)

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(parse_on_worker, "def first():\n    return 1\n")
            second = executor.submit(parse_on_worker, "def second():\n    return 2\n")
            self.assertEqual(first.result(timeout=20).symbols[0].name, "first")
            self.assertEqual(second.result(timeout=20).symbols[0].name, "second")

    CASES = {
        "javascript": (
            "src/app.js",
            "class Widget { render() { return 1; } }\nfunction run() { return 2; }\nconst mapItem = (x) => x;\n",
            {("Widget", "class"), ("render", "method"), ("run", "function"), ("mapItem", "function")},
        ),
        "typescript": (
            "src/app.ts",
            "class Widget { render(): number { return 1; } }\nfunction run(value: string) { return value; }\n",
            {("Widget", "class"), ("render", "method"), ("run", "function")},
        ),
        "tsx": (
            "src/app.tsx",
            "export default function App() { return <main />; }\n",
            {("App", "function")},
        ),
        "python": (
            "src/app.py",
            "class Widget:\n    def render(self):\n        return 1\n\ndef run(value):\n    return value\n",
            {("Widget", "class"), ("render", "method"), ("run", "function")},
        ),
        "java": (
            "src/App.java",
            "class Widget { int render() { return 1; } }\nclass App { void run() {} }\n",
            {("Widget", "class"), ("render", "method"), ("App", "class"), ("run", "method")},
        ),
        "c": (
            "src/app.c",
            "struct Widget { int value; };\nint run(int value) { return value; }\n",
            {("Widget", "class"), ("run", "function")},
        ),
        "cpp": (
            "src/app.cpp",
            "class Widget { int render() { return 1; } };\nint run(int value) { return value; }\n",
            {("Widget", "class"), ("render", "method"), ("run", "function")},
        ),
        "go": (
            "src/app.go",
            "package main\ntype Widget struct{}\nfunc (w Widget) Render() int { return 1 }\nfunc Run() {}\n",
            {("Widget", "class"), ("Render", "method"), ("Run", "function")},
        ),
    }

    def test_extracts_functions_classes_and_methods_for_each_language(self):
        for language, (path, source, expected) in self.CASES.items():
            with self.subTest(language=language):
                result = extract_symbols(path, source)
                actual = {(symbol.name, symbol.symbol_type) for symbol in result.symbols}
                self.assertIsNone(result.parse_error)
                self.assertTrue(expected.issubset(actual), (expected, actual))

    def test_preserves_parent_and_one_based_source_ranges(self):
        result = extract_symbols("src/app.py", "class Box:\n    def open(self):\n        return True\n")
        method = next(symbol for symbol in result.symbols if symbol.name == "open")
        self.assertEqual(method.parent_symbol, "Box")
        self.assertEqual(method.start_line, 2)
        self.assertEqual(method.end_line, 3)
        self.assertIn("def open", method.content)

    def test_empty_unsupported_and_syntax_error_inputs_are_safe(self):
        self.assertEqual(extract_symbols("src/empty.py", "").symbols, [])
        unsupported = extract_symbols("data/file.json", '{"key": true}')
        self.assertEqual(unsupported.parse_error, "unsupported language")
        malformed = extract_symbols("src/broken.py", "def broken(:\n    pass\n")
        self.assertEqual(malformed.parse_error, "syntax errors found")


if __name__ == "__main__":
    unittest.main()
