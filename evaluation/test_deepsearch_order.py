import json
import sys

import evaluate_deepsearch_official as evaluation


def test_scored_rows_follow_inputs_when_questions_repeat(tmp_path, monkeypatch):
    items = [
        {"question": "same", "answer": "A", "prediction": "wrong", "messages": []},
        {"question": "same", "answer": "A", "prediction": "A", "messages": []},
    ]
    for n in range(1, 4):
        (tmp_path / f"iter{n}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))

    def judge(item):
        verdict = "Correct" if item["prediction"] == item["answer"] else "Incorrect"
        return dict(item, judgement=verdict)

    monkeypatch.setattr(evaluation, "call_llm_judge", judge)
    monkeypatch.setattr(evaluation.concurrent.futures, "as_completed", lambda fs: reversed(list(fs)))
    monkeypatch.setattr(evaluation.AutoTokenizer, "from_pretrained", lambda *args: None)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--input_folder", str(tmp_path),
                                      "--restore_result_path", str(tmp_path / "summary.jsonl")])
    evaluation.main()

    for n in range(1, 4):
        rows = (tmp_path / f"iter{n}_scored.jsonl").read_text().splitlines()
        assert [json.loads(row)["judgement"] for row in rows] == ["Incorrect", "Correct"]
