"""Log-probabilities, entropy and loss at response positions.

Only response tokens go through lm_head (the vocabulary has 248k entries; prompt positions would cost several GB more),
and lm_head runs in fp32: around 20, bf16 logits are only accurate to about 0.1, which would distort the QD score.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def response_positions(prompt_lens, resp_lens, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(row, position) of every response token in a right-padded batch, ordered by row, then position."""
    P = torch.as_tensor(prompt_lens, device=device, dtype=torch.long)
    R = torch.as_tensor(resp_lens, device=device, dtype=torch.long)
    bidx = torch.repeat_interleave(torch.arange(len(R), device=device), R)
    first = torch.repeat_interleave(P, R)
    seg_start = torch.repeat_interleave(torch.cumsum(R, 0) - R, R)
    within = torch.arange(int(R.sum()), device=device) - seg_start
    return bidx, first + within


def response_logprobs(
    hidden: torch.Tensor,
    input_ids: torch.Tensor,
    bidx: torch.Tensor,
    tpos: torch.Tensor,
    head_w32: torch.Tensor,
    *,
    with_entropy: bool,
    chunk: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """log p of the token at tpos (predicted from the hidden state at tpos-1) and the entropy of that prediction (no gradient)."""
    h = hidden[bidx, tpos - 1]
    targets = input_ids[bidx, tpos]
    lps, ents = [], []
    with torch.autocast(device_type=h.device.type, enabled=False):
        for s in range(0, h.shape[0], chunk):
            logp = torch.log_softmax(F.linear(h[s : s + chunk].float(), head_w32), dim=-1)
            lps.append(logp.gather(-1, targets[s : s + chunk, None]).squeeze(-1))
            if with_entropy:
                with torch.no_grad():
                    ents.append(-(logp.exp() * logp).sum(-1))
    return torch.cat(lps), (torch.cat(ents) if with_entropy else None)


def objective(tok_logp: torch.Tensor, weights: torch.Tensor, kind: str, denom: float) -> torch.Tensor:
    """sum_t w_t * (-log p_t) / denom.

    kind="ce": w_t is the mask or weight; kind="dft": w_t is also multiplied by sg(p_t) (DFT, Wu et al. 2025, Eq. 9).
    denom is the loss-token count of the whole global batch. Every micro-batch divides by the same number, so the accumulated
    gradient is exactly the token average over the global batch.
    """
    ce = -tok_logp
    w = weights * torch.exp(tok_logp).detach() if kind == "dft" else weights
    return (ce * w).sum() / denom
