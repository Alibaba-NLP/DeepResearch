import runpy
import sys
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


class AgentFoldRetryTest(unittest.TestCase):
    def test_invalid_compression_does_not_dispatch_an_extra_tool_call(self):
        # Avoid loading the tokenizer or registering live tools during import.
        with patch("transformers.AutoTokenizer.from_pretrained"), patch.dict(sys.modules, {
            "inference.tool_search": Mock(),
            "inference.tool_visit": Mock(),
        }), patch.object(sys, "path", sys.path.copy()):
            run = runpy.run_path(str(Path(__file__).with_name("infer.py")))["call_llm_with_tool"]

        first = "</think><tool_call>first</tool_call>"
        invalid = "</think><compress>bad JSON</compress><tool_call>second</tool_call>"
        valid = invalid.replace("bad JSON", '{"compress_range": [0], "compress_text": "summary"}')
        responses = [first, invalid, valid, "</think><answer>done</answer>"]
        tool = Mock(return_value=("call", "result"))
        with patch.dict(run.__globals__, get_llm_response_nonstream=Mock(side_effect=responses),
                        execute_tool=tool), patch("time.sleep"):
            trajectory = run(
                {"question": "test"}, SimpleNamespace(max_turn=3, debug=False)
            )

        self.assertEqual([c.args[0] for c in tool.call_args_list], [
            first.split("</think>")[1], valid.split("</think>")[1],
        ])
        self.assertIn("summary", trajectory)
        self.assertIn("<answer>done</answer>", trajectory)
