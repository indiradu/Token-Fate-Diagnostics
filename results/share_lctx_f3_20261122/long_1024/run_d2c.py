"""wordlock_sweep_20261127_long_d2c: LONG SEQUENCES, LLaDA-8B, 1024 answer tokens (GSM8K-held 512); adds d2c:WINO and d2c:PC-Sampler (repo configs). Copied from wordlock_sweep_20261122_d2c.
GPU. Word-lock sweep, d2Cache-stack arms (github.com/Kamichanw/d2Cache at 79fb5f64, unpatched; the collaborator's Study 5 setup, HANDOFF_FOR_COLLABORATOR.md).
Dense, no cache (cache_cls None), sdpa, block 32, temperature 0, stop_until_eos False (no early stop: every position decoded), at least one word per call (num_transfer_tokens 1).
Arms (one process, model loaded once, interleaved per question with rotation like run_sweep.py):
  d2c:Conf-0.9    strategy vanilla, threshold 0.9                         (this stack's dense anchor; = Fast-dLLM threshold rule)
  d2c:KLASS       strategy klass, kl_threshold 0.01, kl_history_length 2  (configs/generation/klass.yaml; threshold null as in the repo config)
  d2c:EB-Sampler  strategy vanilla, gamma 0.001                           (configs/generation/eb_sampler.yaml)
Prompts, tokenizer chat template and scorer = this sweep's (common.py), identical to run_sweep.py. calls = number of decode steps (len(record.deltas)); calls_per_block from the
leftmost position each step wrote. Usage: PYTHONPATH=<d2c_tf>:<d2c>:<d2Cache> <venv python> run_d2c.py SET SHARD NSHARDS [SMOKE]"""
from __future__ import annotations

import os
import sys
import time

import common as C
import torch

ARMS = {"d2c:Conf-0.9": dict(strategy="vanilla", threshold=0.9),
        "d2c:KLASS": dict(strategy="klass", kl_threshold=0.01, kl_history_length=2, threshold=0.9),   # threshold null: the KL-stable path selects nothing, always top-1 = B0
        "d2c:EB-Sampler": dict(strategy="vanilla", gamma=0.001),
        "d2c:WINO": dict(strategy="wino", wide_in_thres=0.7, narrow_out_thres=0.9),          # configs/generation/wino.yaml
        "d2c:PC-Sampler": dict(strategy="vanilla", debias=True, clip_alpha=10.0)}             # configs/generation/pc_sampler.yaml (src/third_party/llada_corpus.json), one word per call
GEN_OF = {"he164": 1024, "math108": 1024, "kod_held": 1024, "gsm_held": 512}
MASK, EOS = 126336, 126081


def main():
    s, shard, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    smoke = len(sys.argv) > 4 and sys.argv[4] == "SMOKE"
    assert GEN_OF[s] == C.GEN, f"set {s} needs SWEEP_GEN={GEN_OF[s]}"
    arms = [a for a in os.environ.get("D2C_ARMS", ",".join(ARMS)).split(",") if a]
    es = [dict(e, _set=s) for e in C.rows(C.OUT / f"manifests/{s}.jsonl")][shard::n]
    if smoke:
        es = es[:2]
    C.gpu_guard()
    from omegaconf import OmegaConf
    from src.generation import generate
    from src.utils.models import load_pretrained_model
    from transformers import AutoTokenizer
    ck = str(C.CHECKPOINT)
    model = load_pretrained_model(OmegaConf.create({"model": {"name": "llada-inst", "path": ck}}), trust_remote_code=True, torch_dtype=torch.bfloat16,
                                  attn_implementation="sdpa").eval().to("cuda")
    tok = AutoTokenizer.from_pretrained(ck, trust_remote_code=True)

    def run(arm, e):
        p = C.prompt_ids(tok, e).reshape(1, -1).to("cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            rec = generate(model, p, attention_mask=torch.ones_like(p), max_new_tokens=C.GEN, block_length=C.BLOCK, num_transfer_tokens=1, temperature=0.0, alg="maskgit_plus",
                           mask_token_id=MASK, eos_token_id=EOS, stop_until_eos=False, cache_cls=None, ignore_unknown_args="forbid", **ARMS[arm])
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        toks = [int(v) for v in rec[-1].generated_tokens[0].tolist()]
        P = int(p.shape[1])
        blocks, words = [], []
        for d in rec.deltas:
            ti = d.transfer_index[0] if isinstance(d.transfer_index, tuple) else d.transfer_index
            ti = ti.reshape(-1).long().cpu()
            if ti.dtype == torch.bool:
                ti = ti.nonzero().reshape(-1)
            pos = ti                                         # d2Cache transfer indices are relative to the generated part
            if pos.numel() == 0:                             # WINO can have a step that only takes words back
                words.append(0)
                continue
            assert int(pos.max()) < C.GEN
            blocks.append(int(pos.min()) // C.BLOCK)
            words.append(int(ti.numel()))
        return {"tokens": toks, "latency_s": dt, "nfe": len(rec.deltas), "text": C._decode_response(tok, toks), "prompt_length": P, "decoder": "d2cache",
                "calls_per_block": [blocks.count(k) for k in range(C.GEN // C.BLOCK)], "words_per_call": sum(words) / max(len(words), 1), "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30}

    path = C.OUT / f"records/{'smoke_' if smoke else ''}{s}_s{shard}of{n}.jsonl"
    done = {(r["example_id"], r["arm"]) for r in C.rows(path) if r.get("status") == "ok"}
    print(f"[d2c] {s} shard {shard}/{n}: {len(es)} questions, arms {arms}, GPU {C.gpu_name()}", flush=True)
    for a in arms:
        run(a, es[0])                                      # warm-up (not recorded)
    started = time.time()
    for i, e in enumerate(es):
        rot = i % len(arms)
        for arm in arms[rot:] + arms[:rot]:
            if (e["example_id"], arm) in done:
                continue
            C.gpu_guard()
            d = run(arm, e)
            correct, status = C.score_paper_generation(d["text"], e)
            if status in ("sandbox_error", "sandbox_unavailable"):
                raise SystemExit(f"{status} while scoring: abort")
            C.append(path, dict(d, example_id=e["example_id"], arm=arm, set=s, correct=(None if correct is None else bool(correct)), scoring_status=status, first_eos=C.first_eos(d["tokens"]),
                                gpu=C.gpu_name(), host=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID"), status="ok", gen_length=C.GEN))
        print(f"[d2c {s}_s{shard}of{n}] {i + 1}/{len(es)} {e['example_id']} ({(time.time() - started) / 3600:.2f} h)", flush=True)
    print(f"[d2c] {s} shard {shard}/{n} done", flush=True)


if __name__ == "__main__":
    main()
