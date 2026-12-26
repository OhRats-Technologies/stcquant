"""The `water` command.

    water models                      # what can be downloaded, with sizes
    water run qwen3.5-4b:4.0b         # download a model and serve it
    water start qwen3.5-4b:4.0b       # the same in the background; water status, water stop
    water connect opencode            # add the running model to a coding agent
    water ui                          # the web interface
    water update                      # the newest version
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ORG = "OhRats"
SUFFIX = "-Water"
PORT = 8000


class CommandError(RuntimeError):
    """Something the user can fix; shown without a traceback."""


def on_mac() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _hub(path: str) -> list:
    with urllib.request.urlopen(f"https://huggingface.co/api/models{path}", timeout=30) as answer:
        return json.load(answer)


def published() -> Dict[str, str]:
    """Repositories by the name `water run` takes, such as `qwen3.5-4b`."""
    repos = [m["id"] for m in _hub(f"?author={ORG}&limit=1000")]
    return {r.split("/")[1][: -len(SUFFIX)].lower(): r for r in sorted(repos) if r.endswith(SUFFIX)}


def sizes(repo: str) -> Dict[str, int]:
    """Bytes of every size of a model."""
    total: Dict[str, int] = {}
    for f in _hub(f"/{repo}/tree/main?recursive=true"):
        folder, _, rest = f["path"].partition("/")
        if f["type"] == "file" and rest:
            total[folder] = total.get(folder, 0) + f["size"]
    return {folder: n for folder, n in total.items() if folder[0].isdigit() or folder[0] == "m"}


def _table(rows: Dict[str, int]) -> str:
    return "\n".join(f"  {name:12} {n / 1e9:6.1f} GB" for name, n in rows.items())


def find(model: str) -> Tuple[str, str]:
    """Folder and name of a model: a folder on disk, or `name:size` from Hugging Face, downloaded if it is not here."""
    if os.path.isfile(os.path.join(model, "config.json")):
        return model, "/".join(os.path.abspath(model).split(os.sep)[-2:])
    name, _, size = model.partition(":")
    repos = published()
    repo = repos.get(name.lower())
    if repo is None:
        raise CommandError(f"{name!r} is neither a model folder nor a published model. Published: {', '.join(repos)}")
    choices = sizes(repo)
    if size not in choices:
        wrong = f"{repo} has no size {size!r}." if size else "Choose a size."
        raise CommandError(f"{wrong}\n{_table(choices)}\nFor example: water run {name}:{next(iter(choices))}")
    from huggingface_hub import snapshot_download

    print(f"{repo} {size}: {choices[size] / 1e9:.1f} GB, downloaded once", flush=True)
    return os.path.join(snapshot_download(repo, allow_patterns=[f"{size}/*"]), size), f"{repo.split('/')[1]}/{size}"


def _beside(args: argparse.Namespace, folder: str, name: str) -> List[str]:
    """Server options for what the model needs beside its pack, downloaded here unless the user names a folder."""
    from water.serving.companions import companions_of, fetch_drafter, fetch_original, weight_bytes

    needs, source, drafter = companions_of(name), args.source_dir, args.draft_dir
    if needs and not source:
        source = fetch_original(needs, folder)
    if needs and not drafter and not args.no_draft:
        import torch

        drafter = fetch_drafter(needs)
        free, both = torch.cuda.mem_get_info()[0], weight_bytes(folder) + weight_bytes(drafter)
        if both >= free:
            print(f"Running without the drafter: with it the weights take {both / 1e9:.1f} GB, and {free / 1e9:.1f} GB are free.", flush=True)
            drafter = None
    return [*(["--source-dir", source] if source else []), *(["--draft-dir", drafter] if drafter else [])]


def run(args: argparse.Namespace, rest: List[str]) -> None:
    if on_mac():
        from water.metal import server
    elif sys.platform == "linux":
        from water.serving import http_api as server
    else:
        raise CommandError("Water runs on Linux with an NVIDIA GPU and on Macs with Apple silicon. On Windows, use WSL 2.")
    if on_mac() and not args.context:
        raise CommandError("Add the number of tokens to make room for, such as --context 32768. More takes more memory.")
    folder, name = find(args.model)
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        kind = json.load(f)["model_type"]
    if on_mac() and not kind.startswith("muse"):
        raise CommandError(f"The Mac server runs Muse Glimmer only so far, not {kind}.")
    print(f"When it is ready, connect an agent from another terminal: water connect opencode --port {args.port}", flush=True)
    if on_mac():
        where = ["--pack-dir", folder, "--name", name, "--context", str(args.context)]
    else:
        where = ["--model-dir", folder, "--model-name", name, "--max-seq-len", str(args.context or 0), *_beside(args, folder, name)]
    server.main([*where, "--port", str(args.port), *rest])


def _background(action: str, *arguments) -> None:
    from water.serving import background

    try:
        getattr(background, action)(*arguments)
    except background.ServerError as exc:
        raise CommandError(str(exc)) from None


def start(args: argparse.Namespace, rest: List[str]) -> None:
    _background("start", args.given, args.port)


def connect(args: argparse.Namespace, rest: List[str]) -> None:
    from water.serving import agents

    remove = ["--remove"] if args.remove else []
    raise SystemExit(agents.main([*([args.agent] if args.agent else []), "--url", f"http://127.0.0.1:{args.port}/v1", *remove]))


def models(args: argparse.Namespace, rest: List[str]) -> None:
    if args.model:
        repo = published().get(args.model.lower())
        if repo is None:
            raise CommandError(f"No published model is called {args.model!r}.")
        print(_table(sizes(repo)))
        return
    for name, repo in published().items():
        print(f"{name:24} {'  '.join(sizes(repo))}")


def ui(args: argparse.Namespace, rest: List[str]) -> None:
    from water_server.api import run_server

    has_screen = sys.platform == "darwin" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    run_server(host=args.host, port=args.port, open_browser=has_screen and not args.no_browser)


def update(args: argparse.Namespace, rest: List[str]) -> None:
    """Run the installer of this copy again. It pulls the source and brings the libraries in line with it."""
    source = Path(__file__).resolve().parents[1]
    home = source.parent
    if source.name != "source" or not (home / "python").is_dir():
        raise CommandError(f"This copy runs from {source}, which the installer did not make. Update it with git.")

    def git(*command: str) -> str:
        return subprocess.run(["git", "-C", str(source), *command], check=True, capture_output=True, text=True).stdout.strip()

    before = git("rev-parse", "HEAD")
    command = shutil.which("water")
    places = {"WATER_HOME": str(home), **({"WATER_BIN": os.path.dirname(command)} if command else {})}
    if subprocess.run(["sh", str(source / "site" / "install.sh"), "--update"], env={**os.environ, **places}).returncode:
        raise CommandError("The update stopped. The message above says why.")
    changes = git("log", "--format=  %s", f"{before}..HEAD")
    print(f"What changed:\n{changes}\nRestart a running server to use it." if changes else "Water was up to date.")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="water", description="Run compressed language models on your own computer.")
    commands = ap.add_subparsers(required=True, metavar="command")

    for name, action, text in (
        ("run", run, "download a model and serve it until Ctrl+C"),
        ("start", start, "the same in the background"),
    ):
        p = commands.add_parser(name, help=text, epilog="Other options go to the server, such as --cpu-embed.")
        p.add_argument("model", help="name:size, such as qwen3.5-4b:4.0b, or a folder")
        p.add_argument("--context", type=int, help="tokens to make room for; without it, what fits on the GPU")
        p.add_argument("--port", type=int, default=PORT)
        if not on_mac():
            p.add_argument("--no-draft", action="store_true", help="leave out the drafter, for a longer context")
            p.add_argument("--draft-dir", help="use this drafter instead of the published one")
            p.add_argument("--source-dir", help="folder of the original model, instead of downloading what the pack leaves out")
        p.set_defaults(run=action)

    p = commands.add_parser("stop", help="stop a server that `water start` began")
    p.add_argument("--port", type=int)
    p.set_defaults(run=lambda args, rest: _background("stop", args.port))

    p = commands.add_parser("status", help="what runs in the background")
    p.set_defaults(run=lambda args, rest: _background("status"))

    p = commands.add_parser("connect", help="add the running model to a coding agent; without a name, list the agents")
    p.add_argument("agent", nargs="?")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--remove", action="store_true", help="take Water out of the agent's settings")
    p.set_defaults(run=connect)

    p = commands.add_parser("models", help="list published models, or the sizes of one")
    p.add_argument("model", nargs="?")
    p.set_defaults(run=models)

    p = commands.add_parser("ui", help="open the web interface's server")
    p.add_argument("--host")
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.add_argument("--port", type=int)
    p.set_defaults(run=ui)

    p = commands.add_parser("update", help="install the newest version")
    p.set_defaults(run=update)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = parser()
    given = list(sys.argv[1:] if argv is None else argv)
    args, rest = ap.parse_known_args(given)
    args.given = given[1:]
    if rest and args.run not in (run, start):
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    try:
        args.run(args, rest)
    except CommandError as exc:
        raise SystemExit(f"water: {exc}") from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
