"""Talk to a running LoraCraft from the command line. Standard library only: any Python 3.10+ runs it.

    lc.py up                                   make sure LoraCraft answers, starting it if needed
    lc.py api METHOD PATH [-q KEY=VALUE ...] [--body JSON | --body-file FILE]
                                               one request; PATH is after /api, e.g. projects/1
    lc.py schema [NAME]                        a type from the API schema, e.g. RunSettingsIn; none: list them
    lc.py wait-tagging PROJECT_ID              wait for auto-captioning to finish
    lc.py wait-run RUN_ID [--timeout SECONDS]  wait for a training run to end
    lc.py wait-generation BATCH_ID [--timeout SECONDS]
                                               wait for a batch of images to be drawn

Answers are printed as JSON. Exit 1 means refused or failed, with the reason on stderr.
LORACRAFT_URL overrides the address (default http://127.0.0.1:8600).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = os.environ.get("LORACRAFT_URL", "http://127.0.0.1:8600").rstrip("/")


class Refused(Exception):
    pass


def request(method: str, path: str, body=None, timeout: float = 120, prefix: str = "/api/"):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"{BASE}{prefix}{path.lstrip('/')}", data=data, method=method.upper())
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            text = response.read().decode()
    except urllib.error.HTTPError as error:
        raise Refused(f"{error.code}: {error.read().decode(errors='replace')}") from None
    return json.loads(text) if text else None


def answers() -> bool:
    try:
        request("GET", "settings", timeout=5)
        return True
    except (urllib.error.URLError, OSError, Refused):
        return False


def up(_args) -> int:
    if answers():
        print(json.dumps({"url": BASE, "started": False}))
        return 0
    command = shutil.which("loracraft")
    if command is None:
        print("LoraCraft is not running and the `loracraft` command is not on PATH", file=sys.stderr)
        return 1
    port = BASE.rsplit(":", 1)[-1]
    log = os.path.join(tempfile.gettempdir(), "loracraft-server.log")
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    with open(log, "ab") as out:
        subprocess.Popen(
            [command, "--port", port],
            stdout=out,
            stderr=out,
            stdin=subprocess.DEVNULL,
            creationflags=flags,
            start_new_session=sys.platform != "win32",
        )
    for _ in range(120):
        if answers():
            print(json.dumps({"url": BASE, "started": True, "log": log}))
            return 0
        time.sleep(1)
    print(f"LoraCraft did not answer within two minutes; see {log}", file=sys.stderr)
    return 1


def api(args) -> int:
    body = None
    if args.body_file:
        with open(args.body_file, encoding="utf-8-sig") as f:
            body = json.load(f)
    elif args.body is not None:
        body = json.loads(args.body)
    path = args.path
    if args.query:
        path += "?" + urllib.parse.urlencode([tuple(item.split("=", 1)) for item in args.query])
    print(json.dumps(request(args.method, path, body), ensure_ascii=False, indent=1))
    return 0


def schema(args) -> int:
    schemas = request("GET", "openapi.json", prefix="/")["components"]["schemas"]
    if not args.name:
        print("\n".join(sorted(schemas)))
        return 0
    if args.name not in schemas:
        print(f"No such type; one of: {', '.join(sorted(schemas))}", file=sys.stderr)
        return 1
    print(json.dumps(schemas[args.name], ensure_ascii=False, indent=1))
    return 0


def wait_tagging(args) -> int:
    while True:
        state = request("GET", f"projects/{args.project_id}/tagging")
        job = state["job"]
        if job is None or not job["running"]:
            break
        time.sleep(5)
    print(
        json.dumps(
            {
                "job": job,
                "suggestions": len(state["suggestions"]),
                "with_issues": sum(bool(s["issues"]) for s in state["suggestions"]),
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return 1 if job and job["errors"] else 0


def wait_run(args) -> int:
    deadline = time.time() + args.timeout if args.timeout else None
    said = None
    while True:
        run = request("GET", f"runs/{args.run_id}")
        progress = run["progress"]
        line = (run["status"], progress["phase"], progress["epoch"])
        if line != said:  # one line per change of phase or round, not per poll
            said = line
            total = progress["total_steps"] or "?"
            print(
                f"{run['status']} {progress['phase'] or ''} round {progress['epoch']} "
                f"step {progress['step']}/{total} loss {progress['loss_avg']}",
                file=sys.stderr,
                flush=True,
            )
        if run["status"] not in ("queued", "running"):
            break
        if deadline and time.time() > deadline:
            print(json.dumps(run, ensure_ascii=False, indent=1))
            print("Still training; wait again to carry on", file=sys.stderr)
            return 1
        time.sleep(15)
    print(json.dumps(run, ensure_ascii=False, indent=1))
    return 0 if run["status"] == "done" else 1


def wait_generation(args) -> int:
    deadline = time.time() + args.timeout if args.timeout else None
    said = None
    while True:
        batch = request("GET", f"generations/{args.batch_id}")
        line = f"{batch['status']} {batch['phase'] or ''} {batch['num_drawn']}/{batch['num_images']}"
        if line != said:
            said = line
            print(line, file=sys.stderr, flush=True)
        active = batch["status"] in ("queued", "running")
        if not active or (deadline and time.time() > deadline):
            break
        time.sleep(15)
    print(json.dumps(batch, ensure_ascii=False, indent=1))
    if active:
        print("Still drawing; wait again to carry on", file=sys.stderr)
    return 0 if batch["status"] == "done" else 1


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        # Piped output is in the ANSI code page on Windows, which lacks many characters that captions have.
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="lc.py", description="Talk to a running LoraCraft.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("up").set_defaults(func=up)
    p = commands.add_parser("api")
    p.add_argument("method")
    p.add_argument("path")
    p.add_argument("-q", "--query", action="append", metavar="KEY=VALUE", help="a query parameter, encoded")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--body")
    group.add_argument("--body-file")
    p.set_defaults(func=api)
    p = commands.add_parser("schema")
    p.add_argument("name", nargs="?")
    p.set_defaults(func=schema)
    p = commands.add_parser("wait-tagging")
    p.add_argument("project_id", type=int)
    p.set_defaults(func=wait_tagging)
    p = commands.add_parser("wait-run")
    p.add_argument("run_id", type=int)
    p.add_argument("--timeout", type=float, default=0)
    p.set_defaults(func=wait_run)
    p = commands.add_parser("wait-generation")
    p.add_argument("batch_id", type=int)
    p.add_argument("--timeout", type=float, default=0)
    p.set_defaults(func=wait_generation)
    args = parser.parse_args()
    try:
        return args.func(args)
    except Refused as error:
        print(error, file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError) as error:
        print(f"LoraCraft does not answer at {BASE} ({error}); run `lc.py up`", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
