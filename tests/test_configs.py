"""Configs: the 0.8B configs may differ from base.yaml only in hardware settings and evaluation tasks; the protocol must be the same."""
import sys
from pathlib import Path

import yaml

from qdmask.config import load_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate  # noqa: E402
import run_matrix  # noqa: E402

BASE = ROOT / "configs" / "base.yaml"
SMALL = ROOT / "configs" / "qwen35_0.8b_4090.yaml"
TEACHER = ROOT / "configs" / "qwen35_0.8b_4090_teacher.yaml"


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def test_small_config_only_changes_hardware_and_tasks():
    base = flat(yaml.safe_load(BASE.read_text()))
    small = flat(yaml.safe_load(SMALL.read_text()))
    changed = {k for k in base.keys() | small.keys() if base.get(k) != small.get(k)}
    assert changed == {
        "train.micro_batch",     # 24 GB of memory; global_batch is unchanged, so the accumulated gradient is equivalent
        "score.logit_chunk",     # affects memory only
        "model.name", "model.text_params",
        "sweep.eval_tasks", "main.eval_tasks",
    }


def test_eval_tasks():
    base = load_config(str(BASE))
    assert run_matrix.main_tasks(base) == ["gsm8k_test", "gsm8k_pass8", "math500"]  # 2B results are unaffected
    assert run_matrix.sweep_tasks(base) == ["gsm8k_dev"]
    small = load_config(str(SMALL))
    assert "smallmath" in run_matrix.main_tasks(small)
    assert run_matrix.sweep_tasks(small)[0] == "gsm8k_dev"  # only the development set is used to choose the learning rate
    for t in run_matrix.main_tasks(small) + run_matrix.sweep_tasks(small):
        assert t in evaluate.TASKS
    assert evaluate.TASKS["smallmath"] == {"split": "smallmath", "kind": "math", "sample": False}


def test_server_requirements_pin_cuda_13_0():
    # CUDA is pinned to 13.0: otherwise vLLM's dependencies pull nvcc 13.5, which does not match torch's 13.0 headers
    req = (ROOT / "requirements-server.txt").read_text()
    for line in ("cuda-toolkit[nvcc,cccl]==13.0.3", "nvidia-nvjitlink==13.0.88.*", "cuda-bindings==13.0.*"):
        assert line in req.splitlines(), line


def test_vllm_engine_disables_flashinfer_sampler():
    src = (ROOT / "scripts" / "evaluate.py").read_text()
    init = src[src.index("class VllmEngine"):src.index("from vllm import LLM")]
    assert 'os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")' in init


def test_teacher_config_only_changes_training_solutions():
    small = flat(yaml.safe_load(SMALL.read_text()))
    teacher = flat(yaml.safe_load(TEACHER.read_text()))
    changed = {k for k in small.keys() | teacher.keys() if small.get(k) != teacher.get(k)}
    assert changed == {"data.train_solutions", "train.micro_batch", "main.conditions"}
    assert teacher["main.conditions"][:7] == small["main.conditions"]  # the first 7 conditions come first, in the same order
    assert set(teacher["main.conditions"][7:]) == {"ent20", "qd10", "rand10", "qd80", "rand80"}
    assert teacher["data.train_solutions"] == "qwen35_4b"
    assert teacher["train.global_batch"] == small["train.global_batch"] and teacher["train.micro_batch"] == 4
