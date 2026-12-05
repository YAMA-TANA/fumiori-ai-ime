"""Exercise the real Windows ranker pipe and the Mozc session preedit separately."""

import argparse
from contextlib import contextmanager
import json
import os
import re
import subprocess
import sys
from statistics import median
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from client.windows_pipe import PersistentPipeClient
from scripts.benchmark_live_conversion import fixtures

ROOT = Path(__file__).resolve().parents[1]
ROMAJI = (
    "kyoujunokouginikougisuru",
    "amewonamenagaraamewonagameta",
    "hanawokandekarahanawotunda",
    "hasiwowatattekarahashidetabeta",
    "kinou,atarashiikinouwotuikashita",
    "taijuuwohakari,kyoriwohakari,jikanwohakaru",
    "tukitotikyuunokyoriwohakaru",
    "inbouwohakaru",
)

# Capture only the synthetic benchmark requests on an isolated pipe.
SERVER = """
import json, sys
from pathlib import Path
import ranker.ranker as server
process = server.process_line
with Path(sys.argv[2]).open('a', encoding='utf-8', buffering=1) as trace:
    def capture(line, ranker):
        request = json.loads(line)
        response = process(line, ranker)
        if request.get('inference_trigger') == 'realtime':
            print(json.dumps({'request': request,
                              'response': json.loads(response) if response else None},
                             ensure_ascii=False), file=trace)
        return response
    server.process_line = capture
    sys.exit(server.main(sys.argv[3:]))
"""


def stats(client):
    return client.send_raw({"command": "stats", "request_id": "benchmark-stats"})["stats"]


def run_pipe(client):
    cases = []
    for cache in ("cold", "warm"):
        for request, expected in fixtures():
            started = perf_counter()
            try:
                response = client.send_raw(request, timeout_ms=3_000)
            except TimeoutError:
                cases.append({"expected": "".join(expected), "cache": cache, "status": "timeout"})
                continue
            elapsed = round(1_000 * (perf_counter() - started), 3)
            winners = {item["id"]: item["winner_id"] for item in response["segments"]}
            actual = [
                next(item["text"] for item in segment["candidates"] if item["id"] == winners[segment["id"]])
                for segment in request["segments"]
            ]
            cases.append({"expected": "".join(expected), "actual": "".join(actual),
                          "exact": expected == actual, "cache": cache,
                          "status": "response", "ipc_ms": elapsed})
    return cases


def native_output(output):
    value = output.split("preedit {", 1)[-1].split("\n}", 1)[0] if "preedit {" in output else ""
    return {
        "preedit": "".join(json.loads(token) for token in re.findall(r'(?m)^\s+value: ("(?:[^"\\]|\\.)*")', value)),
        "revision": int(field[1]) if (field := re.search(r"fumiori_live_revision: (\d+)", output)) else None,
        "pending": "fumiori_live_pending: true" in output,
        "adopted": "fumiori_live_adopted: true" in output,
    }


def run_native(executable, environment, profile_root, trace):
    profile_root.mkdir()
    results = []
    for index, ((request, expected), keys) in enumerate(zip(fixtures(), ROMAJI)):
        # A standalone Mozc session with a new dictionary history per case.
        options = "context.fumiori_async_live=true"
        profile = profile_root / f"profile-{index}"
        scenario = profile_root / f"scenario-{index}.tsv"
        scenario.write_text("\n".join((
            "SET_CONFIG\tuse_realtime_conversion\ttrue",
            "SET_CONFIG\tincognito_mode\ttrue",
            "SEND_KEY\tON",
            *(f'SEND_KEY_WITH_OPTION\t"{key}"\t{options}' for key in keys),
            "SHOW_OUTPUT",
            "FUMIORI_ASSERT_STALE",
            "FUMIORI_WAIT",
            "SHOW_OUTPUT",
            "SEND_KEY\tEnter",
            "SHOW_RESULT",
        )) + "\n", encoding="utf-8")
        offset = trace.stat().st_size if trace.is_file() else 0
        result = subprocess.run(
            [str(executable), "--test", "--dictionary=oss", f"--profile={profile}",
             f"--input={scenario}"],
            capture_output=True, env=environment, encoding="utf-8", errors="replace",
            timeout=30,
        )
        if result.returncode:
            raise RuntimeError(f"Mozc session failed for {keys}:\n{result.stdout}\n{result.stderr}")
        # SHOW_OUTPUT includes the session ID at the beginning of the output.
        states = [native_output(item) for item in re.split(r"\n(?=id: \d+\n)", result.stdout)
                  if "preedit {" in item]
        before, after = states[-2:] if len(states) >= 2 else ({}, states[-1] if states else {})
        with trace.open(encoding="utf-8") as captured:
            captured.seek(offset)
            records = [json.loads(line) for line in captured]
        reading = "".join(request["composition"]["readings"])
        matched = [item for item in records
                   if "".join(item["request"].get("composition", {}).get("readings", [])) == reading]
        final_request = (matched or records or [{}])[-1]
        results.append({"expected": "".join(expected), "reading": reading, "keys": keys,
                        "before": before, "after": after, "exact": after.get("preedit") == "".join(expected),
                        "native_candidate_batch": final_request, "stdout": result.stdout})
    return results


@contextmanager
def running_ranker(model, compute_mode):
    pipe = rf"\\.\pipe\fumiori-live-test-{uuid4().hex}"
    with TemporaryDirectory() as directory:
        root = Path(directory)
        settings = root / "settings.json"
        settings.write_text(json.dumps({"compute_mode": compute_mode, "user_correction_priority": False}),
                            encoding="utf-8")
        trace = root / "requests.jsonl"
        environment = {**os.environ, "LOCALAPPDATA": str(root), "YAMATANA_LIVE_CONVERSION": "1",
                       "YAMATANA_RANKER_PIPE": pipe, "YAMATANA_CANDIDATE_STORE": str(root / "vectors.sqlite3")}
        with (root / "server.log").open("w+", encoding="utf-8") as log:
            server = subprocess.Popen(
                [sys.executable, "-c", SERVER, str(ROOT), str(trace), "--pipe", pipe, "--no-ui",
                 "--backend", "dual_encoder", "--ensemble-model", str(model.resolve()),
                 "--settings-file", str(settings)],
                cwd=ROOT, env=environment, stdout=log, stderr=log,
            )
            client = PersistentPipeClient(pipe)
            try:
                for _ in range(60):
                    if server.poll() is not None:
                        log.seek(0)
                        raise RuntimeError(log.read())
                    try:
                        stats(client)
                        break
                    except (OSError, TimeoutError):
                        sleep(0.05)
                yield client, environment, root, trace
            finally:
                client.close()
                server.terminate()
                server.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--compute-mode", choices=("auto", "cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    with running_ranker(args.model, args.compute_mode) as (client, _, _, _):
        pipe_cases = run_pipe(client)
        result = {"pipe_cases": pipe_cases, "pipe_stats": stats(client),
                  "pipe_timeout_rate": sum(c["status"] == "timeout" for c in pipe_cases) / len(pipe_cases)}
        for phase in ("cold", "warm"):
            cases = [case for case in pipe_cases if case["cache"] == phase]
            times = [case["ipc_ms"] for case in cases if case.get("exact")]
            result[f"pipe_{phase}"] = {
                "exact": sum(case.get("exact", False) for case in cases),
                "total": len(cases), "exact_response_p50_ms": median(times) if times else None,
            }
    if args.native:
        with running_ranker(args.model, args.compute_mode) as (client, environment, root, trace):
            for phase in ("cold", "warm"):
                cases = run_native(args.native.resolve(), environment, root / phase, trace)
                result[f"native_{phase}"] = {
                    "cases": cases, "exact": sum(case["exact"] for case in cases),
                    "total": len(cases),
                    "adoption_rate": sum(case["after"].get("adopted", False) for case in cases) / len(cases),
                    "stats": stats(client),
                }
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
