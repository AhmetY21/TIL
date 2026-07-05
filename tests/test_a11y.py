import sys
import unittest
from unittest.mock import MagicMock, patch

# Mock dependencies before import
sys.modules["google"] = MagicMock()
sys.modules["google.generativeai"] = MagicMock()
sys.modules["markdown"] = MagicMock()
sys.modules["slugify"] = MagicMock()
sys.modules["dotenv"] = MagicMock()

import os
# Ensure root is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Now import the module under test
import generate_lesson

# Mock markdown.markdown specifically to return something predictable
generate_lesson.markdown.markdown = MagicMock(return_value="<p>content</p>")

from generate_lesson import convert_md_to_html, update_index_page, CurriculumMeta

class TestAccessibilityFocusVisible(unittest.TestCase):
    def test_convert_md_to_html_has_focus_visible(self):
        html = convert_md_to_html("# Title", "Title")
        # Check for light mode outline
        self.assertIn("*:focus-visible {", html)
        self.assertIn("outline: 2px solid #2563eb", html)
        self.assertIn("outline-offset: 2px", html)
        # Check for dark mode outline
        self.assertIn(".dark *:focus-visible {", html)
        self.assertIn("outline-color: #60a5fa", html)

    @patch('generate_lesson.safe_write')
    @patch('glob.glob')
    def test_update_index_page_has_focus_visible(self, mock_glob, mock_write):
        mock_glob.return_value = []

        meta = CurriculumMeta(
            subject="Test",
            slug="test",
            subtitle="Subtitle",
            prompt_domain="Domain",
            curriculum_file="test.json"
        )

        update_index_page(meta)

        self.assertTrue(mock_write.called, "safe_write should be called")
        args, _ = mock_write.call_args
        content = args[1]

        self.assertIn("*:focus-visible {", content)
        self.assertIn("outline: 2px solid var(--primary)", content)
        self.assertIn("outline-offset: 2px", content)

if __name__ == '__main__':
    unittest.main()
