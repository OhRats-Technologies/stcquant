#!/usr/bin/env python3
"""Check that guesses, rewinds and saved states never change greedy output of `MuseSession`.

  PYTHONCASEOK=1 PYTHONPATH=. python scripts/test_metal_muse_session.py --pack-dir PACK --drafter DRAFT --ids ids.npy

With an exact cache the tokens must be equal, except where the model itself ties within the logit tolerance. `--long-ids` checks the
logits of the packed cache instead.
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.metal_dflash import MetalDFlash  # noqa: E402
from water.metal_muse import MetalMuse  # noqa: E402
from water.metal_muse_session import MuseSession  # noqa: E402
from water.metal_muse_state import StateStore  # noqa: E402
from water.metal_session import Sampling  # noqa: E402
from water.targets.metal_kv_synth import SEAL  # noqa: E402
from water.targets.metal_parity import PARITY_REL_L2, compare_logits  # noqa: E402

GREEDY = Sampling(0, 1)


def packed_logits(m: MetalMuse, drafter: MetalDFlash, ids: list) -> int:
    """With a packed cache, logits after a restore or a rewind must match a fresh read of the same tokens.

    K4V2 rounds differently when tokens arrive in other batches, so this allows a small difference; a lost or stale row is
    far above it. The lengths put the end of the tokens on both sides of every boundary of the packer.
    """
    failed, tail = 0, m.exact_tail

    def logits(session: MuseSession, prompt: list) -> np.ndarray:
        list(session.complete(prompt, 1, GREEDY))
        m.run(m.check, prompt[-1:], len(prompt) - 1)
        return m.softcap(m.raw_logits(m.check, 0)).copy()

    def poison() -> None:
        for layer in m.layers:
            for buf in (layer.k_cache, layer.v_cache, *layer.packed, *layer.sinks):
                m.be.write(buf, np.full(buf.nbytes // 2, np.float16(5.0)).view(np.uint8))

    # (tokens of the first conversation, tokens the next prompt shares with it)
    cases = [(tail + 178, tail + 173), (tail + SEAL + 1, tail + SEAL), (2305, 2304), (2431, 2400), (4741, 4741), (4741, 4000), (6000, 4060)]
    for length, shared in cases:
        prompt = ids[:shared] + ids[7000:7040]
        with tempfile.TemporaryDirectory(dir=os.environ.get("CLAUDE_JOB_DIR")) as folder:
            store = StateStore(folder, 2**32, m, drafter, "test")
            saved = MuseSession(m, drafter, store, [], copy_match=0, seed=0)
            live = MuseSession(m, drafter, None, [], copy_match=0, seed=0)  # before the tokens: a new session empties the cache
            list(saved.complete(ids[:length + 1], 1, GREEDY))
            store.save(saved._cached)
            live._cached = list(saved._cached)
            rewound = logits(live, prompt) if m.can_continue_at(shared) else None
            poison()
            m.rewind(0)
            saved._cached = []
            restored, stats = logits(saved, prompt), saved.stats
            if not stats.restored_tokens:  # the state could not continue there, so the session saves one that can
                poison()
                saved.forget()
                again = logits(saved, prompt)
                ok = saved.stats.restored_tokens == shared and float(np.abs(again - restored).max()) < 0.1 * float(np.ptp(restored))
                failed += not ok
                print(f"[{'ok' if ok else 'FAIL'}] packed cache, {length} tokens, {shared} shared, asked again: reused {saved.stats.reused_tokens}, "
                      f"largest logit difference {np.abs(again - restored).max():.3f}", flush=True)
        poison()
        m.rewind(0)
        fresh = logits(MuseSession(m, drafter, None, [], copy_match=0, seed=0), prompt)
        for name, got, stats in (("rewound", rewound, live.stats), ("restored", restored, stats)):
            if got is None:
                print(f"[--] packed cache, {length} tokens, {shared} shared, {name}: cannot continue there")
                continue
            r = compare_logits([(fresh, got)])
            oldest = max(0, length - tail - SEAL)  # the first exact row in a saved state
            expected = shared if name == "rewound" or oldest == 0 or shared - m.window >= oldest else 0
            right = (stats.restored_tokens if name == "restored" else stats.reused_tokens) == expected
            ok = r["mean_kl_nats"] < 0.02 and r["mean_rel_l2"] < 0.1 and right
            failed += not ok
            print(f"[{'ok' if ok else 'FAIL'}] packed cache, {length} tokens, {shared} shared, {name}: reused {stats.reused_tokens}, "
                  f"KL {r['mean_kl_nats']:.1e}, relative L2 {r['mean_rel_l2']:.2e}, logit spread {np.ptp(fresh):.1f}", flush=True)
    end = MuseSession(m, drafter, None, [], copy_match=0, seed=0)
    got = list(end.complete(ids[: m.context - 3], 100, GREEDY))
    ok = len(got) == 4 and end.stats.finish == "context"
    print(f"[{'ok' if ok else 'FAIL'}] generation up to the last token of the context: {len(got)} tokens, {end.stats.finish}")
    return failed + (not ok)


def exact_tokens(args: argparse.Namespace, taps: list) -> int:
    ids, failed, ties = [int(t) for t in np.load(args.ids)], 0, {}
    m = MetalMuse(args.pack_dir, 4096, check_tokens=16, prompt_tokens=128, ring_rows=2560, packed_cache=False, taps=taps,
                  tuning_cache=args.tuning_cache, log=lambda line: None)
    drafter = MetalDFlash(args.drafter, m, args.tuning_cache) if args.drafter else None

    def gap(prompt: list, token: int, other: int) -> float:
        """How far `other` is behind `token` after `prompt`, as a share of the spread of the logits."""
        list(MuseSession(m, None, None, [], copy_match=0, seed=0).complete(prompt, 1, GREEDY))
        m.run(m.check, prompt[-1:], len(prompt) - 1)
        logits = m.raw_logits(m.check, 0)
        return float((logits[token] - logits[other]) / logits.std())

    def report(name: str, session: MuseSession, prompt: list, got: list, want: list) -> None:
        nonlocal failed
        at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        s, verdict = session.stats, "ok"
        if got != want:
            ties[name] = (prompt + want[:at], want[at], got[at])
            verdict = "differs"
        print(f"[{verdict}] {name}: {at} of {len(want)} tokens equal, reused {s.reused_tokens} ({s.restored_tokens} from disk), "
              f"rounds {dict(s.rounds)}, accepted {dict(s.accepted)}, {s.new_tokens / max(s.decode_seconds, 1e-9):.1f} tok/s", flush=True)

    texts = {"text": ids[:500], "repeated text": ids[:300] + ids[100:300], "long text": ids}
    plain, want = MuseSession(m, None, None, [], copy_match=0, seed=0), {}
    for name, prompt in texts.items():
        want[name] = list(plain.complete(prompt, args.new, GREEDY))
    with tempfile.TemporaryDirectory(dir=os.environ.get("CLAUDE_JOB_DIR")) as folder:
        sessions = {"copy": MuseSession(m, None, StateStore(folder, 2**30, m, None, "test"), [], copy_match=3, seed=0)}
        if drafter:
            sessions["drafter"] = MuseSession(m, drafter, None, [], copy_match=0, seed=0)
            sessions["both"] = MuseSession(m, drafter, StateStore(folder, 2**30, m, drafter, "test"), [], copy_match=3, seed=0)
        for kind, session in sessions.items():
            for name, prompt in texts.items():
                report(f"{kind}, {name}", session, prompt, list(session.complete(prompt, args.new, GREEDY, checkpoints=(200,))), want[name])
            if session.store:
                report(f"{kind}, back to the first text", session, texts["text"], list(session.complete(texts["text"], args.new, GREEDY)), want["text"])
                fresh = MuseSession(m, session.drafter, StateStore(folder, 2**30, m, session.drafter, "test"), [], copy_match=3, seed=0)
                report(f"{kind}, state read by a new session", fresh, ids, list(fresh.complete(texts["long text"], args.new, GREEDY)), want["long text"])
                failed += fresh.stats.restored_tokens == 0
    for name, (prompt, token, other) in ties.items():  # rounding may decide between tokens closer than the logit tolerance
        behind = gap(prompt, token, other)
        failed += not 0 <= behind <= PARITY_REL_L2
        print(f"[{'ok' if 0 <= behind <= PARITY_REL_L2 else 'FAIL'}] {name}: the other token is {behind:.4f} of the logit spread behind, "
              f"a tie within {PARITY_REL_L2}")
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--drafter")
    ap.add_argument("--ids", help="npy file with at least 600 token ids of text")
    ap.add_argument("--long-ids", help="npy file with at least 7400 token ids: check the packed cache instead; needs --drafter")
    ap.add_argument("--new", type=int, default=96, help="tokens to generate per comparison")
    ap.add_argument("--tuning-cache", default=os.path.expanduser("~/.cache/ohrats-water/metal-dev/muse_tuning.json"))
    args = ap.parse_args()
    if not (args.ids or args.long_ids):
        raise SystemExit("give --ids or --long-ids")
    taps = []
    if args.drafter:
        with open(os.path.join(args.drafter, "config.json")) as f:
            taps = json.load(f)["dflash_config"]["target_layer_ids"]
    if args.long_ids:  # a separate run, because two models do not fit
        m = MetalMuse(args.pack_dir, 7300, check_tokens=16, prompt_tokens=128, ring_rows=4096, packed_cache=True, taps=taps,
                      tuning_cache=args.tuning_cache, log=lambda line: None)
        failed = packed_logits(m, MetalDFlash(args.drafter, m, args.tuning_cache), [int(t) for t in np.load(args.long_ids)])
    else:
        failed = exact_tokens(args, taps)
    print("all session checks passed" if not failed else f"{failed} session checks FAILED")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
