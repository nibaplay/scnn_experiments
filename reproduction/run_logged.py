"""Run project Python with one UTF-8 log, including stderr on Windows PS 5.1."""
import argparse
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--log", type=Path, required=True)
parser.add_argument("command", nargs=argparse.REMAINDER)
args = parser.parse_args()
command = args.command[1:] if args.command[:1] == ["--"] else args.command
if not command:
    parser.error("a Python command is required after --")
args.log.parent.mkdir(parents=True, exist_ok=True)
with args.log.open("w", encoding="utf-8") as stream:
    status = subprocess.run([sys.executable, *command], stdout=stream, stderr=subprocess.STDOUT)
sys.exit(status.returncode)
