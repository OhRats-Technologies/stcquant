"""Static dev server for site/ that disables caching, so edited ES modules always reload."""
import functools, http.server, sys

class NoCache(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
handler = functools.partial(NoCache, directory=sys.argv[2] if len(sys.argv) > 2 else "site")
http.server.ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()
