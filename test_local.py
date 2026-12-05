"""Local test harness for the Vercel web version of the Mini LLM.

1. Calls api/generate.py's generate_text() directly: prompt "ROMEO:",
   temperature 0.8, 300 new characters, timed.
2. Serves the same handler class over real HTTP and POSTs to it,
   the way Vercel will invoke it.

Run: .venv/bin/python test_local.py
"""

import importlib.util
import json
import threading
import time
import urllib.request
from http.server import HTTPServer

HERE = __file__.rsplit("/", 1)[0]

spec = importlib.util.spec_from_file_location(
    "generate", f"{HERE}/api/generate.py"
)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


def main():
    print("== direct generation ==")
    t0 = time.time()
    text = gen.generate_text("ROMEO:", temperature=0.8, max_chars=300)
    dt = time.time() - t0
    assert text.startswith("ROMEO:"), "output must start with the prompt"
    print(f"generated {len(text)} chars total in {dt:.2f}s "
          f"({dt / 300 * 1000:.1f} ms per new char)")
    print("--- sample ---")
    print(text)
    print("--------------")

    print("== HTTP handler ==")
    server = HTTPServer(("127.0.0.1", 0), gen.handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/generate",
        data=json.dumps(
            {"prompt": "JULIET:", "temperature": 0.8, "max_chars": 120}
        ).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read())
    server.shutdown()
    assert payload["text"].startswith("JULIET:")
    print(f"HTTP POST ok, {len(payload['text'])} chars returned")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
