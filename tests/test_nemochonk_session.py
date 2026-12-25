"""Prefix reuse against cold runs on a NemoChonk pack.

Usage: PYTHONPATH=. python tests/test_nemochonk_session.py <model_dir> <max_seq_len> [headroom MiB]
"""
import sys
from threading import Event

import torch

import water.runtime.generic_runner as runners
from water.runtime.prefix_session import PrefixSession
from water.runtime.sampling import SamplingParams
from water.serving.loaders import open_model

GREEDY = SamplingParams(temperature=0.0)


def generate(s, prompt, n, cancel=None):
    toks, st = [], {}
    for t, st in s.generate(prompt, n, GREEDY, cancel):
        toks += t
    return toks, st


def divergence(p, q):
    return (p.softmax(-1) * (p.log_softmax(-1) - q.log_softmax(-1))).sum().item()


class Tape:
    """Which chunks and steps the runner computed for each path of tokens, so that they can be computed again.

    Rounding alone can send a token to other experts, so a prompt cut in other places gives other logits.
    The same cuts without a session must give the same ones.
    """

    def __init__(self, r):
        self.r, self.prompt, self.last, self.calls = r, [], (), {(): []}
        self.chunks, self.step = r.decoder.chunks, r.decode_step
        self.replaying = False
        r.decoder.chunks = self.recorded_chunks
        r.decode_step = lambda token, pos: self.keep([token], pos, self.step) or self.step(token, pos)

    def recorded_chunks(self, embed, ids, pos0, *rest):
        start = 0
        for chunk in self.chunks(embed, ids, pos0, *rest):
            if not self.replaying:
                self.keep(ids[start:chunk[0]], pos0 + start, None)
            start = chunk[0]
            yield chunk

    def keep(self, ids, pos, step):
        before = tuple(self.prompt[:pos]) if pos < len(self.prompt) else self.last
        assert len(before) == pos, (len(before), pos)
        self.last = before + tuple(ids)
        self.calls[self.last] = self.calls[before] + [(list(ids), pos, step)]

    def replay(self, path):
        self.r.reset_state()
        self.replaying = True
        for ids, pos, step in self.calls[tuple(path)]:
            step(ids[0], pos) if step else self.r.prefill(ids, pos)
        self.replaying = False


def next_logits(tape, s):
    """Logits after a fixed token at the end of the path, computed on the live caches."""
    return tape.step(1000, len(s.path.ids))[-1].float().clone()


def check(tape, s, prompt, label, want_reuse):
    r = tape.r
    tape.prompt = prompt
    toks, st = generate(s, prompt, 8)
    warm = next_logits(tape, s)
    assert s.path.ids == prompt + toks, label
    n = len(s.path.ids)
    saved = [rows[:, :n].cpu() for rows in r.attention_rows], [t.clone() for t in s.path.states[len(s.path.ids)]]
    tape.replay(s.path.ids)
    kl = divergence(next_logits(tape, s), warm)
    for rows, old in zip(r.attention_rows, saved[0]):
        rows[:, :n].copy_(old)
    for d, v in zip(r.recurrent_state(), saved[1]):
        d.copy_(v)
    print(f"{label}: cached {st['prefix_cached_tokens']} of {len(prompt)}, prefill {st['prefill_ms']} ms, KL to the same calls without a session {kl:.1e}")
    assert st["prefix_cached_tokens"] == want_reuse, (label, st, want_reuse)
    assert abs(kl) < 1e-4, label
    return toks


def main():
    if len(sys.argv) > 3:
        runners.HEADROOM_BYTES = int(sys.argv[3]) << 20
    model = open_model(sys.argv[1], torch.device("cuda"), int(sys.argv[2]), (0, 0), True, None)
    r = model.runner
    r.capture_decode_graph()
    ids = model.tokenizer.encode(open("water/planning/kv_math.py", encoding="utf-8").read())
    s = PrefixSession(r, ())
    tape = Tape(r)
    a = ids[:3000]
    ta = check(tape, s, a, "cold", 0)
    a2 = a + ta + ids[3000:3100]
    check(tape, s, a2, "next turn", len(a) + len(ta))
    a3 = a + ids[500:700]
    check(tape, s, a3, "diverge at the prompt end", len(a))
    check(tape, s, ids[100:400], "other conversation", 0)
    assert len(s.parked) == 1
    check(tape, s, a3 + ids[:50], "return to the parked one", len(a3))
    cancel = Event()
    tape.prompt = a3 + ids[:900]
    g = s.generate(a3 + ids[:900], 50, GREEDY, cancel)
    for _ in range(3):
        next(g)
    g.close()
    check(tape, s, a3 + ids[:900] + ids[5:9], "after an abandoned stream", len(a3) + 900)
    cancel.set()
    tape.prompt = ids[1:2500]
    assert generate(s, ids[1:2500], 5, cancel)[0] == []
    check(tape, s, ids[1:2500], "after a cancelled prefill", 2048)
    n = r.max_seq_len
    full = (ids * (n // len(ids) + 1))[1:n - 3]
    tape.prompt = full
    toks, _ = generate(s, full, 100)
    assert len(full) + len(toks) in (n, n + 1), (len(full), len(toks), n)
    print("nemochonk session: ok")


if __name__ == "__main__":
    main()
