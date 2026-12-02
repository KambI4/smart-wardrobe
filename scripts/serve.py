"""Run both development servers in this console until the user stops them."""
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    for port in (8000, 5173):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                sys.exit(f"Port {port} is in use. Close the existing server and run START.cmd again.")
    children = []
    try:
        children.append(subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app",
                                          "--host", "127.0.0.1", "--port", "8000"], cwd=ROOT))
        children.append(subprocess.Popen([shutil.which("node"), "node_modules/vite/bin/vite.js",
                                          "--configLoader", "native"], cwd=ROOT / "frontend"))
        url = "http://127.0.0.1:5173"
        opened = False
        while True:
            for child in children:
                if child.poll() is not None:
                    sys.exit(f"Server stopped (exit {child.returncode}).")
            if not opened:
                try:
                    with urllib.request.urlopen(url + "/api/health", timeout=2) as response:
                        if response.status == 200:
                            print(f"Open {url} | Ctrl+C to stop", flush=True)
                            webbrowser.open(url)
                            opened = True
                except (OSError, urllib.error.URLError):
                    pass
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
            child.wait()


if __name__ == "__main__":
    main()
