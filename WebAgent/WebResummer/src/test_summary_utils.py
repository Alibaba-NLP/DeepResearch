import unittest
from unittest.mock import patch

from summary_utils import call_resum_server


class SummaryTest(unittest.TestCase):
    @patch("summary_utils.requests.post")
    def test_empty_summary_does_not_replace_conversation(self, post):
        for text in ("<think>still thinking</think>", "<summary>  </summary>", "   "):
            with self.subTest(text=text):
                post.return_value.json.return_value = {"choices": [{"message": {"content": text}}]}
                self.assertEqual(call_resum_server("history"), "")

    @patch("summary_utils.requests.post")
    def test_keep_nonempty_summary(self, post):
        text = "<think>thinking</think><summary>evidence</summary>"
        post.return_value.json.return_value = {"choices": [{"message": {"content": text}}]}
        self.assertEqual(call_resum_server("history"), "<summary>evidence</summary>")
