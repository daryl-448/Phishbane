import argparse
import json
import logging
import sys
from pathlib import Path

from . import service


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="livecapture")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="the capture service loop")
    run.add_argument("--data", type=Path, required=True)
    status = commands.add_parser("status", help="print queue and capture counts as JSON")
    status.add_argument("--data", type=Path, required=True)
    once = commands.add_parser("once", help="capture one URL now and print the record path")
    once.add_argument("url")
    once.add_argument("--data", type=Path, required=True)
    once.add_argument("--label", choices=("phish", "benign"), default="benign")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    args.data.mkdir(parents=True, exist_ok=True)
    if args.command == "run":
        return service.serve(args.data)
    if args.command == "status":
        print(json.dumps(service.status(args.data), indent=2, sort_keys=True))
        return 0
    record = service.once(args.data, args.url, args.label)
    print(record)
    return 0 if record else 1


if __name__ == "__main__":
    sys.exit(main())
