"""Prefix reuse against cold runs on a NemoChonk pack.

Usage: PYTHONPATH=. python tests/test_nemochonk_session.py <model_dir> <max_seq_len> [headroom MiB]
"""
import sys
from threading import Event

import torch

import water.models.nemochonk_runner as nr
from water.runtime.prefix_session import PrefixSession
from water.runtime.sampling import SamplingParams

GREEDY = SamplingParams(temperature=0.0)


def generate(s, prompt, n, cancel=None):
    toks, st = [], {}
    for t, st in s.generate(prompt, n, GREEDY, cancel):
        toks += t
    return toks, st


def next_logits(r, s):
    """Logits after a fixed token at the end of the path, computed on the live caches."""
    return r.decode_step(1000, len(s.path.ids))[-1].float().clone()


def divergence(p, q):
    return (p.softmax(-1) * (p.log_softmax(-1) - q.log_softmax(-1))).sum().item()


def check(r, s, prompt, label, want_reuse):
    toks, st = generate(s, prompt, 8)
    warm = next_logits(r, s)
    assert s.path.ids == prompt + toks, label
    saved = r.attention_kv[:, :len(s.path.ids)].cpu(), [t.clone() for t in s.path.states[len(s.path.ids)]]
    r.reset_state()
    r.prefill(s.path.ids)
    cold = next_logits(r, s)
    # The same tokens without a session, the last ones as steps. Rounding alone can send a token to other
    # experts, so a session may differ from a cold prompt by about as much as this does.
    r.reset_state()
    n = len(prompt)
    r.prefill(s.path.ids[:n])
    for i in range(n, len(s.path.ids)):
        r.decode_step(s.path.ids[i], i)
    noise = divergence(cold, next_logits(r, s))
    r.attention_kv[:, :saved[0].shape[1]].copy_(saved[0])
    for d, v in zip(r.recurrent_state(), saved[1]):
        d.copy_(v)
    kl = divergence(cold, warm)
    print(f"{label}: cached {st['prefix_cached_tokens']} of {len(prompt)}, prefill {st['prefill_ms']} ms, warm-vs-cold KL {kl:.1e}, without a session {noise:.1e}")
    assert st["prefix_cached_tokens"] == want_reuse, (label, st, want_reuse)
    assert kl < max(2e-3, 3 * noise), label
    return toks


def main():
    if len(sys.argv) > 3:
        nr.HEADROOM_BYTES = int(sys.argv[3]) << 20
    r = nr.NemoChonkRunner(sys.argv[1], max_seq_len=int(sys.argv[2]), verbose=False)
    r.capture_decode_graph()
    ids = r.tokenizer.encode(open("water/planning/kv_math.py", encoding="utf-8").read())
    s = PrefixSession(r, ())
    a = ids[:3000]
    ta = check(r, s, a, "cold", 0)
    a2 = a + ta + ids[3000:3100]
    check(r, s, a2, "next turn", len(a) + len(ta))
    a3 = a + ids[500:700]
    check(r, s, a3, "diverge at the prompt end", len(a))
    check(r, s, ids[100:400], "other conversation", 0)
    assert len(s.parked) == 1
    check(r, s, a3 + ids[:50], "return to the parked one", len(a3))
    cancel = Event()
    g = s.generate(a3 + ids[:900], 50, GREEDY, cancel)
    for _ in range(3):
        next(g)
    g.close()
    check(r, s, a3 + ids[:900] + ids[5:9], "after an abandoned stream", len(a3) + 900)
    cancel.set()
    assert generate(s, ids[1:2500], 5, cancel)[0] == []
    check(r, s, ids[1:2500], "after a cancelled prefill", 2048)
    n = r.max_seq_len
    full = (ids * (n // len(ids) + 1))[1:n - 3]
    toks, _ = generate(s, full, 100)
    assert len(full) + len(toks) in (n, n + 1), (len(full), len(toks), n)
    print("nemochonk session: ok")


if __name__ == "__main__":
    main()
