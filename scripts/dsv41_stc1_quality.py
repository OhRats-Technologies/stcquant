#!/usr/bin/env python3
"""Phase 4 quality and runtime probe for dsv41_local/stc-1.0, reusing run_dsv41_8gb_local.py unchanged.

The runner's main() builds the stc-1.0 model and then calls Transformer.forward on its prompt. This
wrapper pre-imports the same `model` module and intercepts that first forward: it scores the
QUALITY_TEXTS of dsv41_phase_eval.py with full-sequence logits (teacher forcing), compares them to a
reference dump from dsv41_phase_eval.py, then times a short greedy decode of the runner's own prompt.

  PYTHONPATH=. python scripts/dsv41_stc1_quality.py --ref-logits ref.pt --out result.json \
      -- --local-dir dsv41_local --tier stc-1.0 --vram-gb 24 --no-vision --max-new-tokens 8
"""
import argparse
import json
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

import run_dsv41_8gb_local as L
from dsv41_phase_eval import QUALITY_TEXTS


class _Done(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref-logits', required=True)
    ap.add_argument('--ref-name', default='ref')
    ap.add_argument('--extra-ref', action='append', default=[], help='name=path of more dumps to compare')
    ap.add_argument('--decode-tokens', type=int, default=8)
    ap.add_argument('--out', required=True)
    args, rest = ap.parse_known_args()
    rest = [r for r in rest if r != '--']
    local_dir = rest[rest.index('--local-dir') + 1]
    inf_dir = os.path.join(local_dir, '_deepseek_inf')

    ip = types.ModuleType("image_processor")
    ip.IMAGE, ip.IMAGE_END, ip.IMAGE_NEW_LINE, ip.IMAGE_START = 0, 1, 2, 3
    sys.modules["image_processor"] = ip
    L.install_pytorch_kernel_shim()
    sys.path.insert(0, inf_dir)
    import model as ds_model

    refs = {args.ref_name: torch.load(args.ref_logits)}
    for kv in args.extra_ref:
        k, p = kv.split('=', 1)
        refs[k] = torch.load(p)
    state = {"full": False, "busy": False}
    head_fwd = ds_model.ParallelHead.forward

    def head_forward(self, x, full_logits=False):
        return head_fwd(self, x, full_logits=full_logits or state["full"])
    ds_model.ParallelHead.forward = head_forward

    base_forward = ds_model.Transformer.forward
    report = {"artifact": "dsv41_local/stc-1.0", "runner": "scripts/run_dsv41_8gb_local.py", "runner_args": rest}

    def forward(self, input_ids, start_pos=0, images=None, token_types=None):
        if state["busy"]:
            return base_forward(self, input_ids, start_pos, images, token_types)
        state["busy"] = True
        dev = input_ids.device
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V4.1-Flash-1214", trust_remote_code=True)
        report["vram_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
        rows = []
        for name, text in QUALITY_TEXTS:
            ids = tok.encode(text)[:256]
            state["full"] = True
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.device(dev):
                _, lg, _ = base_forward(self, torch.tensor([ids], dtype=torch.long, device=dev), 0)
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            state["full"] = False
            lg = lg[0].float()
            tgt = torch.tensor(ids[1:], device=dev)
            lp = lg[:-1].log_softmax(-1)
            row = {"text": name, "tokens": len(ids), "prefill_s": round(dt, 2),
                   "nll": round(float(-lp.gather(1, tgt[:, None]).mean()), 5)}
            for rn, ref in refs.items():
                r = ref[name]
                assert r["ids"] == ids, name
                rl = r["logits"].to(dev).float()
                rlp = rl[:-1].log_softmax(-1)
                kl = (rlp.exp() * (rlp - lp)).sum(-1)
                row[rn] = {"ref_nll": round(float(-rlp.gather(1, tgt[:, None]).mean()), 5),
                           "kl_ref_to_this_mean": round(float(kl.mean()), 5),
                           "top1_agreement": round(float((rl.argmax(-1) == lg.argmax(-1)).float().mean()), 4)}
            rows.append(row)
            print("[quality] " + json.dumps(row), flush=True)
        report["quality"] = rows
        # Short greedy decode of the runner's prompt to time the existing stc-1.0 path.
        ids = input_ids[0].tolist()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.device(dev):
            out, _, _ = base_forward(self, input_ids, 0)
        torch.cuda.synchronize(); report["prompt_prefill_s"] = round(time.perf_counter() - t0, 2)
        gen, pos, steps = [int(out[0])], len(ids), []
        for _ in range(args.decode_tokens):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.device(dev):
                out, _, _ = base_forward(self, torch.tensor([[gen[-1]]], device=dev), pos)
            torch.cuda.synchronize(); steps.append(time.perf_counter() - t0)
            gen.append(int(out[0])); pos += 1
        report["decode_ms_per_tok_all"] = [round(1000 * s, 1) for s in steps]
        warm = steps[1:] if len(steps) > 1 else steps
        report["decode_tok_s_after_first"] = round(len(warm) / sum(warm), 3)
        report["decode_text"] = tok.decode(gen, skip_special_tokens=True)
        report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        with open(args.out, 'w') as f:
            json.dump(report, f, indent=2)
        print("[done] " + json.dumps({k: v for k, v in report.items() if k != 'quality'}), flush=True)
        raise _Done()

    ds_model.Transformer.forward = forward
    sys.argv = [L.__file__] + rest
    try:
        L.main()
    except _Done:
        pass


if __name__ == '__main__':
    main()
