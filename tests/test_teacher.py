"""Teacher solutions: extracting them from teacher output, replacing the human solutions, keeping result directories apart."""
import json

import pytest
import yaml

from qdmask import data as qdata
from qdmask import paths
from qdmask.paths import ROOT

QUESTION = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many?"
TEACHER_OUT = ("In April, Natalia sold 48 clips.\nIn May she sold half as many: 48 / 2 = 24 clips.\n"
               "Altogether: 48 + 24 = 72 clips.\n#### 72")


def test_teacher_solution_format():
    sol = qdata.teacher_solution(TEACHER_OUT, "72")
    assert sol == TEACHER_OUT  # already in the standard format: kept as it is
    assert sol.count("####") == 1 and sol.endswith("\n#### 72")
    # Anything after "####" is dropped; the answer is rewritten as the gold answer
    assert qdata.teacher_solution(TEACHER_OUT.replace("#### 72", "#### 72 clips\nHope this helps!"), "72").endswith("\n#### 72")
    assert qdata.teacher_solution(TEACHER_OUT.replace("#### 72", "#### 1,234"), "1234").endswith("\n#### 1234")
    # Rejected: wrong answer, no ####, no number after #### (e.g. a Markdown heading), almost no reasoning
    assert qdata.teacher_solution(TEACHER_OUT.replace("#### 72", "#### 71"), "72") is None
    assert qdata.teacher_solution(TEACHER_OUT.replace("#### 72", "The answer is 72."), "72") is None
    assert qdata.teacher_solution("#### Step 1\n48 / 2 = 24\n#### 72", "72") is None
    assert qdata.teacher_solution("So 72.\n#### 72", "72") is None


def test_teacher_solution_tail_matches_masks():
    from qdmask import masks

    sol = qdata.teacher_solution(TEACHER_OUT, "72")
    offsets = [(i, i + 1) for i in range(len(sol))] + [(len(sol), len(sol))]  # one token per character
    tail = masks.tail_flags(sol, offsets)
    assert "".join(sol[a:b] for (a, b), t in zip(offsets[:-1], tail[:-1]) if t) == "#### 72"


def _setup(tmp_path, monkeypatch, tag):
    d = tmp_path / "data"
    rows = [{"idx": i, "question": f"q{i}", "solution": f"human {i}\n#### {i}", "gold": str(i)} for i in range(6)]
    qdata.write_jsonl(d / "processed" / "gsm8k_train.jsonl", rows)
    (d / "splits.json").write_text(json.dumps({"train": [0, 1, 2, 3], "dev": [4, 5]}))
    cfg = yaml.safe_load((ROOT / "configs" / "qwen35_0.8b_4090_teacher.yaml").read_text())
    cfg["data"]["train_solutions"] = tag
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("QD_DATA", str(d))
    monkeypatch.setenv("QD_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("QD_TMP", str(tmp_path / "tmp"))
    monkeypatch.setenv("QD_CONFIG", str(cfg_path))
    return d, cfg


def test_load_train_replaces_solutions(tmp_path, monkeypatch):
    d, cfg = _setup(tmp_path, monkeypatch, "t1")
    with pytest.raises(SystemExit, match="gen_teacher"):
        qdata.load_train(cfg)  # teacher solutions not generated yet
    qdata.write_jsonl(qdata.teacher_path("t1"), [{"idx": 0, "solution": "teacher 0\n#### 0"},
                                                 {"idx": 2, "solution": "teacher 2\n#### 2"}])
    got = qdata.load_train(cfg)
    assert [(r["idx"], r["solution"]) for r in got] == [(0, "teacher 0\n#### 0"), (2, "teacher 2\n#### 2")]
    assert got[0]["question"] == "q0" and got[0]["gold"] == "0"
    # Development problems must not appear in the training solutions
    qdata.write_jsonl(qdata.teacher_path("t1"), [{"idx": 4, "solution": "teacher 4\n#### 4"}])
    with pytest.raises(SystemExit, match="development set"):
        qdata.load_train(cfg)
    # Fail if the config differs from the one used for the directories (activate_config not called), so results cannot land elsewhere
    with pytest.raises(SystemExit, match="activate_config"):
        qdata.load_train({**cfg, "data": {**cfg["data"], "train_solutions": "other"}})


def test_human_solutions_unchanged(tmp_path, monkeypatch):
    _, cfg = _setup(tmp_path, monkeypatch, None)
    assert [r["solution"] for r in qdata.load_train(cfg)] == [f"human {i}\n#### {i}" for i in range(4)]
    assert paths.runs_dir() == tmp_path / "runs" and paths.scores_dir() == tmp_path / "data" / "scores"
    assert paths.tmp_dir() == tmp_path / "tmp"


def test_outputs_separated_by_tag(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, "qwen35_4b")
    assert paths.train_tag() == "qwen35_4b"
    assert paths.runs_dir() == tmp_path / "runs" / "qwen35_4b"
    assert paths.scores_dir() == tmp_path / "data" / "scores" / "qwen35_4b"
    assert paths.tmp_dir() == tmp_path / "tmp" / "qwen35_4b"
    monkeypatch.delenv("QD_TMP")
    assert paths.tmp_dir() == tmp_path / "runs" / "qwen35_4b" / "_tmp"


def test_activate_config_sets_env(tmp_path, monkeypatch):
    from qdmask.config import activate_config

    _, cfg = _setup(tmp_path, monkeypatch, "abc")
    monkeypatch.delenv("QD_CONFIG")
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump(cfg))
    assert activate_config(str(other))["data"]["train_solutions"] == "abc"
    assert paths.train_tag() == "abc"


TOK = __import__("os").environ.get("QD_TEST_TOKENIZER")


@pytest.mark.skipif(not TOK, reason="set QD_TEST_TOKENIZER (Qwen3.5 tokenizer directory) to run")
def test_gen_teacher_with_fake_engine(tmp_path, monkeypatch):
    """Run everything in scripts/gen_teacher.py except generation, with a fake engine instead of vLLM."""
    import re
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate
    import gen_teacher
    from transformers import AutoTokenizer

    d, cfg = _setup(tmp_path, monkeypatch, "fake")
    rows = [{"idx": i, "question": f"What is 1 + {i}?", "solution": f"1 + {i} = {1 + i}\n#### {1 + i}", "gold": str(1 + i)}
            for i in range(6)]
    qdata.write_jsonl(d / "processed" / "gsm8k_train.jsonl", rows)
    monkeypatch.setenv("QD_MODEL_DIR", TOK)
    tok = AutoTokenizer.from_pretrained(TOK)
    calls = []

    class Fake:
        def __init__(self, model_dir, ecfg, stop_ids):
            assert "<|im_end|>" in tok.convert_ids_to_tokens(stop_ids)

        def generate(self, prompts, *, n, temperature, top_p, max_tokens, seed):
            calls.append((len(prompts), n, temperature))
            out = []
            for p in prompts:
                text = tok.decode(p)
                assert "<think>\n\n</think>" in text and "####" in text  # thinking off; the prompt asks for the #### format
                i = int(re.search(r"What is 1 \+ (\d+)\?", text).group(1))
                good = f"We add 1 and {i}.\nSo 1 + {i} = {1 + i}.\n#### {1 + i}"
                if temperature == 0:  # greedy: problems 0 and 3 wrong, 1 truncated
                    o = {"text": good.replace(f"#### {1 + i}", "#### 999") if i % 3 == 0 else good,
                         "n_tokens": 20, "finish": "length" if i == 1 else "stop"}
                    out.append([o])
                else:  # retries: 0 still wrong; 3 and 1 correct on the second sample
                    bad = {"text": "I am not sure.\n#### 0", "n_tokens": 5, "finish": "stop"}
                    ok = {"text": good, "n_tokens": 20, "finish": "stop"}
                    out.append([bad] * n if i == 0 else [bad, ok] + [bad] * (n - 2))
            return out

    monkeypatch.setattr(evaluate, "VllmEngine", Fake)
    gen_teacher.main(["--teacher-dir", TOK, "--retries", "3"])
    got = {r["idx"]: r for r in qdata.read_jsonl(qdata.teacher_path("fake"))}
    assert set(got) == {1, 2, 3}  # the training part is 0-3; 0 is dropped, 4 and 5 are development problems
    assert got[2]["attempt"] == "greedy" and got[1]["attempt"] == "sample" and got[3]["attempt"] == "sample"
    assert got[2]["solution"] == "We add 1 and 2.\nSo 1 + 2 = 3.\n#### 3" and got[2]["n_tokens"] > 5
    assert calls == [(4, 1, 0.0), (3, 3, cfg["eval"]["temperature"])]
    s = json.loads(qdata.teacher_path("fake").with_suffix(".summary.json").read_text())
    assert (s["n_train"], s["n_kept"], s["kept_greedy"], s["dropped"], s["greedy_truncated"]) == (4, 3, 1, 1, 1)
    # Training reads the teacher's solutions
    assert [r["solution"] for r in qdata.load_train(cfg)] == [got[i]["solution"] for i in (1, 2, 3)]
    gen_teacher.main(["--teacher-dir", TOK])  # exists: skipped, not overwritten
    assert len(calls) == 2
