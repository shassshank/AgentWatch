"""
Start AgentWatch locally: the API and the dashboard in one command.

    python run.py              # API on :8000, dashboard on :8501
    python run.py --demo       # same, plus a sample trace so the dashboard isn't empty

Press Ctrl+C to stop both. Settings come from .env (see .env.example).
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def wait_for(url: str, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def _stop(signum, frame):
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the AgentWatch API and dashboard.")
    parser.add_argument("--demo", action="store_true", help="send a sample trace once the API is up")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--dashboard-port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true", help="don't open the dashboard in a browser")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, _stop)  # stop cleanly when killed, not only on Ctrl+C

    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    api_base = f"http://localhost:{args.api_port}"
    env = {**os.environ, "AW_API_BASE": api_base}
    procs: list[subprocess.Popen] = []

    try:
        print(f"Starting API on {api_base} ...")
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.api.main:app", "--port", str(args.api_port)],
            cwd=ROOT, env=env,
        ))
        if not wait_for(f"{api_base}/health"):
            print(f"API did not start. Is port {args.api_port} already in use? Try --api-port.")
            return 1

        if args.demo:
            subprocess.run([sys.executable, str(ROOT / "examples" / "hello_trace.py")], cwd=ROOT, env=env)

        print(f"Starting dashboard on http://localhost:{args.dashboard_port} ...")
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "app/dashboard.py",
             "--server.port", str(args.dashboard_port),
             "--server.address", "localhost",
             "--server.headless", "true" if args.no_browser else "false"],
            cwd=ROOT, env=env,
        ))
        print("\nAgentWatch is running. Press Ctrl+C to stop.\n")
        while all(p.poll() is None for p in procs):
            time.sleep(1)
        print("A process exited; shutting down.")
        return 1
    except KeyboardInterrupt:
        print("\nStopping AgentWatch ...")
        return 0
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    sys.exit(main())
