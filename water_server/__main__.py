from __future__ import annotations

import argparse
from water_server.api import run_server

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="OhRats Water independent webserver")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    run_server(host=args.host, port=args.port)
