#!/usr/bin/env python3
"""Chat with a Water pack on an Apple GPU.

  PYTHONCASEOK=1 PYTHONPATH=. python scripts/chat_metal.py --pack-dir P                 interactive
  PYTHONCASEOK=1 PYTHONPATH=. python scripts/chat_metal.py --pack-dir P --prompt "Hi"   one answer

Commands while chatting: /reset forgets the conversation, /exit leaves. Ctrl-C stops the current answer.
Temperature and top-p come from the pack's generation_config.json unless given.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def log(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def report(s) -> str:
    fresh = s.prompt_tokens - s.reused_tokens
    out = f"[prompt {fresh} new + {s.reused_tokens} cached tokens in {s.prefill_seconds:.2f} s"
    if s.decode_seconds:
        out += f", {s.new_tokens} tokens at {s.new_tokens / s.decode_seconds:.1f} per second"
    return out + f", ended by {s.finish or 'interrupt'}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--prompt", help="answer this and exit; '-' reads it from standard input")
    ap.add_argument("--system", help="system message")
    ap.add_argument("--context", type=int, default=8192, help="tokens of context to allocate (default %(default)s)")
    ap.add_argument("--max-new-tokens", type=int, help="limit per answer; default is the rest of the context")
    ap.add_argument("--temperature", type=float, help="0 is greedy")
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--seed", type=int, help="default is a new one per run")
    ap.add_argument("--think", action=argparse.BooleanOptionalAction, help="ask for or suppress a thinking section")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from water.metal_decoder import MetalDecoder
    from water.metal_session import MetalSession, Sampling, stream_text
    from water.targets.metal import MetalBackend
    from water.targets.metal_bench import saved_tuning

    start = time.perf_counter()
    with open(os.path.join(args.pack_dir, "generation_config.json")) as f:
        defaults = json.load(f)
    how = Sampling(defaults["temperature"] if args.temperature is None else args.temperature,
                   defaults["top_p"] if args.top_p is None else args.top_p)
    eos = defaults["eos_token_id"]
    tok = AutoTokenizer.from_pretrained(args.pack_dir)
    decoder = MetalDecoder(args.pack_dir, args.context, saved_tuning(MetalBackend(), args.pack_dir, log), fuse=False)
    seed = int.from_bytes(os.urandom(4), "little") if args.seed is None else args.seed
    session = MetalSession(decoder, eos if isinstance(eos, list) else [eos], seed)
    log(f"loaded in {time.perf_counter() - start:.1f} s: {decoder.be.arch()}, {decoder.be._memory()[0] / 1e9:.2f} GB, "
        f"{args.context}-token context, temperature {how.temperature}, top-p {how.top_p}, seed {seed}")

    def fresh_messages():
        return [{"role": "system", "content": args.system}] if args.system else []

    options = {} if args.think is None else {"enable_thinking": args.think}
    messages = fresh_messages()

    def answer(text: str) -> None:
        messages.append({"role": "user", "content": text})
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False, **options)
        if len(ids) > args.context:
            messages.pop()
            log(f"[the conversation needs {len(ids)} of {args.context} tokens: use /reset or a larger --context]")
            return
        pieces = []
        tokens = session.complete(ids, args.max_new_tokens or args.context, how)
        try:
            for piece in stream_text(tokens, lambda t: tok.decode(t, skip_special_tokens=False)):
                pieces.append(piece)
                print(piece, end="", flush=True)
        except KeyboardInterrupt:
            session.stats.finish = "interrupt"
        print(flush=True)
        messages.append({"role": "assistant", "content": "".join(pieces)})
        log(report(session.stats))

    if args.prompt is not None:
        answer(sys.stdin.read() if args.prompt == "-" else args.prompt)
        return
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text == "/exit":
            return
        if text == "/reset":
            messages = fresh_messages()
        elif text:
            answer(text)


if __name__ == "__main__":
    main()
