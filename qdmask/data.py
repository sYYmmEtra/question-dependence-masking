"""Data: clean the GSM8K solutions, split off a development set, render the chat template, tokenise.

Scoring, training and evaluation all use the `Encoder` below, so response tokens are identical in all three.
The response is tokenised on its own and appended to the prompt (with the Qwen3.5 tokenizer this equals tokenising the whole text).
"""
from __future__ import annotations

import gzip
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from .paths import data_dir

CALC_RE = re.compile(r"<<[^>]*>>")
ANSWER_MARK = "####"
RESPONSE_END = "<|im_end|>"


# --------------------------------------------------------------------------- #
# Cleaning and splitting
# --------------------------------------------------------------------------- #
def clean_solution(answer: str) -> str:
    """Remove GSM8K's calculator annotations <<48/2=24>>; keep the rest, including the final "#### 72"."""
    return CALC_RE.sub("", answer).strip()


def gold_from_solution(answer: str) -> str:
    """Gold answer: the number after ####, without thousands separators."""
    return answer.split(ANSWER_MARK)[-1].strip().replace(",", "")


def smallmath_records(raw: list[dict]) -> list[dict]:
    """Raw SmallMath records -> evaluation records. Evaluation only (600 problems without solutions, see scripts/fetch_smallmath.py)."""
    return [
        {"idx": i, "question": r["problem"], "answer": str(r["answer"]), "level": r["level"],
         "competition": r["source_competition"], "problem_idx": r["problem_idx"]}
        for i, r in enumerate(raw)
    ]


def make_splits(n: int, dev_size: int, seed: int) -> tuple[list[int], list[int]]:
    """Hold out dev_size of the n GSM8K training problems at random. Returns sorted (train indices, dev indices)."""
    if not 0 < dev_size < n:
        raise ValueError(f"dev_size={dev_size} is not in (0, {n})")
    rng = random.Random(seed)
    dev = sorted(rng.sample(range(n), dev_size))
    dev_set = set(dev)
    return [i for i in range(n) if i not in dev_set], dev


# --------------------------------------------------------------------------- #
# Reading and writing
# --------------------------------------------------------------------------- #
def find_jsonl(path: str | Path) -> Path | None:
    """The file itself or its gzipped version (the saved results are stored as .jsonl.gz); None if neither exists."""
    return next((p for p in (Path(path), Path(f"{path}.gz")) if p.exists()), None)


def read_jsonl(path: str | Path) -> list[dict]:
    p = find_jsonl(path) or Path(path)
    with gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def processed_path(name: str) -> Path:
    return data_dir() / "processed" / name


def load_split(name: str) -> list[dict]:
    """train / dev: the two parts of the GSM8K training set; test: GSM8K test set; math500: MATH-500; smallmath: SmallMath.

    Every record has idx and question; GSM8K also has solution (cleaned) and gold; MATH-500 and SmallMath have answer and level.
    """
    if name in ("train", "dev"):
        rows = read_jsonl(processed_path("gsm8k_train.jsonl"))
        splits = json.loads((data_dir() / "splits.json").read_text())
        keep = set(splits[name])
        return [r for r in rows if r["idx"] in keep]
    if name == "test":
        return read_jsonl(processed_path("gsm8k_test.jsonl"))
    if name == "math500":
        return read_jsonl(processed_path("math500.jsonl"))
    if name == "smallmath":
        return read_jsonl(processed_path("smallmath.jsonl"))
    raise ValueError(f"Unknown split {name}")


def train_solutions_tag(cfg: dict) -> str:
    """Source of the training solutions in the config; empty string = GSM8K's human-written solutions."""
    return str(cfg.get("data", {}).get("train_solutions") or "")


def teacher_path(tag: str) -> Path:
    return processed_path(f"train_{tag}.jsonl")


def teacher_solution(text: str, gold: str) -> str | None:
    """Teacher output -> training solution: the reasoning before the first "####", then "#### <gold answer>", the format of
    the human solutions (so the text has exactly one "####" and the answer tail sits in the same place).
    Returns None (drop it) if "####" is missing, the answer after it is wrong, or the reasoning is almost empty.
    """
    from .answer import extract_gsm8k, gsm8k_correct

    if ANSWER_MARK not in text:
        return None
    pred, fmt_ok = extract_gsm8k(text)
    if not fmt_ok or not gsm8k_correct(pred, gold):
        return None
    body = text.split(ANSWER_MARK, 1)[0].rstrip()
    if len(body) < 20:
        return None
    return f"{body}\n{ANSWER_MARK} {gold}"


def load_train(cfg: dict) -> list[dict]:
    """Training problems. With data.train_solutions set, solution is the teacher's; problems the teacher failed are dropped."""
    from .paths import train_tag

    rows = load_split("train")
    tag = train_solutions_tag(cfg)
    if tag != train_tag():
        raise SystemExit(f"train_solutions={tag!r} in the config differs from {train_tag()!r} used for the directories: "
                         "scripts must load the config with config.activate_config")
    if not tag:
        return rows
    path = teacher_path(tag)
    if not path.exists():
        raise SystemExit(f"{path} is missing: run python scripts/gen_teacher.py --tag {tag} --teacher-dir <teacher model dir> first")
    alt = {r["idx"]: r for r in read_jsonl(path)}
    extra = set(alt) - {r["idx"] for r in rows}
    if extra:
        raise SystemExit(f"{path} has {len(extra)} problems outside the training part (the development set must not be used for training)")
    return [{**r, "solution": alt[r["idx"]]["solution"]} for r in rows if r["idx"] in alt]


# --------------------------------------------------------------------------- #
# Template and tokenisation
# --------------------------------------------------------------------------- #
def render_prompt(tokenizer, question: str) -> str:
    """The official chat template with thinking mode off. question="" gives the question-free reference used for scoring.

    For Qwen3.5-2B-Base:
    '<|im_start|>user\\n{question}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n'
    """
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@dataclass
class Encoded:
    prompt_q: list[int]   # prompt with the question
    prompt_0: list[int]   # same template, question left empty
    resp: list[int]       # response tokens; the last one is <|im_end|>
    offsets: list[tuple[int, int]]  # character span of each response token in text; <|im_end|> is (L, L)
    text: str             # response text (without <|im_end|>)


class Encoder:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.end_id = tokenizer.convert_tokens_to_ids(RESPONSE_END)
        if self.end_id is None or self.end_id == tokenizer.unk_token_id:
            raise ValueError(f"The tokenizer has no {RESPONSE_END}")
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.end_id
        self.prompt_0 = self._ids(render_prompt(tokenizer, ""))
        self.template_q_example = render_prompt(tokenizer, "{question}")

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def prompt_ids(self, question: str) -> list[int]:
        return self._ids(render_prompt(self.tok, question))

    def encode(self, question: str, response: str) -> Encoded:
        enc = self.tok(response, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"]) + [self.end_id]
        offsets = [tuple(o) for o in enc["offset_mapping"]] + [(len(response), len(response))]
        return Encoded(self.prompt_ids(question), self.prompt_0, ids, offsets, response)

    def stop_ids(self) -> list[int]:
        ids = {self.end_id}
        if self.tok.eos_token_id is not None:
            ids.add(self.tok.eos_token_id)
        return sorted(ids)
