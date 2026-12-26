import unittest
from unittest.mock import patch

from app.ingestion.file_filter import (
    contains_sensitive_content,
    is_binary_content,
    should_include_file,
)


class FileFilterTests(unittest.TestCase):
    def test_includes_supported_source_file(self):
        self.assertTrue(should_include_file("src/main.py", 120, max_file_size=1000))
        for path in ("src/Main.java", "src/main.c", "include/main.hpp", "cmd/main.go", "docs/guide.mdx"):
            with self.subTest(path=path):
                self.assertTrue(should_include_file(path, 120, max_file_size=1000))

    def test_keeps_common_authentication_source_files(self):
        self.assertTrue(should_include_file("src/auth.ts", 200, max_file_size=1000))
        self.assertTrue(should_include_file("src/token.py", 200, max_file_size=1000))

    def test_excludes_unsafe_and_generated_paths(self):
        excluded = [
            "../outside.py",
            "/absolute/path.py",
            "src\\windows.py",
            "node_modules/pkg/index.js",
            ".next/server/app.js",
            "venv/lib/site.py",
            "src/output.min.js",
            "package-lock.json",
            ".env.local",
            "certs/server.pem",
            "docs/large.md",
            "config/api_key.json",
            "src/client.generated.ts",
            "src/client.g.ts",
            "backend/generated_pb2.py",
            ".npmrc",
            ".pypirc",
            "config/auth.production.yml",
            "config/passwords.json",
        ]
        for path in excluded:
            with self.subTest(path=path):
                size = 2000 if path == "docs/large.md" else 20
                self.assertFalse(should_include_file(path, size, max_file_size=1000))

    def test_excludes_unsupported_extension_and_sensitive_names(self):
        self.assertFalse(should_include_file("image.png", 100, max_file_size=1000))
        self.assertFalse(should_include_file("config/credentials.json", 100, max_file_size=1000))
        self.assertFalse(should_include_file("id_rsa", 100, max_file_size=1000))

    def test_detects_binary_and_common_secret_patterns(self):
        self.assertTrue(is_binary_content(b"print('hello')\x00"))
        self.assertTrue(is_binary_content(b"print('hello')\xff"))
        self.assertFalse(is_binary_content("print('hello')".encode()))
        self.assertTrue(contains_sensitive_content('GITHUB_TOKEN="ghp_abcdefghijklmnopqrstuvwxyz1234567890"'))
        self.assertTrue(contains_sensitive_content("AWS_SECRET_ACCESS_KEY=ABCDEFGHIJKLMNOPQ123"))
        self.assertTrue(contains_sensitive_content("GITHUB_TOKEN=ABCDEFGHIJKLMNOPQ123"))
        self.assertTrue(contains_sensitive_content("-----BEGIN RSA PRIVATE KEY-----"))
        self.assertFalse(contains_sensitive_content("def greet(name): return f'hello {name}'"))

    def test_file_size_limit_can_be_configured(self):
        with patch.dict("os.environ", {"REPOSITORY_MAX_FILE_SIZE_BYTES": "256"}):
            self.assertTrue(should_include_file("src/small.py", 256))
            self.assertFalse(should_include_file("src/large.py", 257))


if __name__ == "__main__":
    unittest.main()
