import http.client
import unittest
from unittest.mock import Mock, patch

from inference.tool_search import Search


class SearchBatchTest(unittest.TestCase):
    @patch("inference.tool_search.http.client.HTTPSConnection")
    def test_bad_response_preserves_other_queries(self, connection):
        good = b'{"organic": [{"title": "Found", "link": "https://example.com"}]}'
        for failure in (b"<html>Bad Gateway</html>", b"\xff", http.client.IncompleteRead(b"")):
            with self.subTest(failure=failure):
                replies = []
                for body in (good, failure, good):
                    response = Mock()
                    response.read.side_effect = [body]
                    replies.append(response)
                connection.return_value.getresponse.side_effect = replies

                result = Search().call({"query": ["first", "middle", "last"]})

                first, middle, last = result.split("\n=======\n")
                self.assertIn("'first' found 1 results", first)
                self.assertIn("'middle'", middle)
                self.assertIn("response", middle)
                self.assertIn("'last' found 1 results", last)
                self.assertNotIn("Bad Gateway", result)
