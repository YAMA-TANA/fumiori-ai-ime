"""Exercise the tray server on a private pipe, with a temporary user profile."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid


def main():
    root = Path(__file__).resolve().parent
    name = r"\\.\pipe\fumiori_test_" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as temp:
        env = dict(
            os.environ,
            LOCALAPPDATA=temp,
            HF_HUB_OFFLINE="1",
            YAMATANA_CANDIDATE_STORE=str(Path(temp) / "test.db"),
        )
        proc = subprocess.Popen(
            [sys.executable, "ai_ime_tray.py", "--server", "--pipe", name],
            cwd=root,
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("Tray server exited before startup")
                try:
                    pipe = open(name, "r+b", buffering=0)
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("Private pipe unavailable")
            with pipe:

                def send(message):
                    pipe.write(json.dumps(message).encode() + b"\n")
                    return json.loads(pipe.readline())

                # Fragmented frame and a second line in the same pipe write.
                frames = [dict(command="stats", request_id="large", pad="x" * 33000),
                          dict(command="stats", request_id="small")]
                pipe.write(b"".join(json.dumps(f).encode() + b"\n" for f in frames))
                for frame in frames:
                    assert json.loads(pipe.readline())["request_id"] == frame["request_id"]

                for index in range(120):
                    seg = dict(
                        id="s0",
                        read="はし",
                        preceding_text="川に架かる" + str(index),
                        following_text="",
                        candidates=[
                            dict(id="c0", text="箸", rank=1),
                            dict(id="c1", text="橋", rank=2),
                        ],
                    )
                    reply = send(
                        dict(
                            request_id=f"focus-{index}",
                            inference_trigger="realtime",
                            segments=[seg],
                        )
                    )
                    assert reply["segments"][0]["winner_id"] in ("c0", "c1"), reply
                    stats = send(dict(command="stats", request_id="stats"))["stats"]
                    if stats.get("parallel_scored"):
                        if "--native" in sys.argv:
                            subprocess.run([root / "build/client.exe", name],
                                           check=True, timeout=15)
                        print("Fumiori 2.8.0 OK - named pipe, ModernBERT 130M + CUDA GPT-2")
                        return
                    time.sleep(0.25)
                raise RuntimeError("CPU responded but CUDA rescoring was unavailable")
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    main()
