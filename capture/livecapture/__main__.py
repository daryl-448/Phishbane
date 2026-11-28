import argparse
import dataclasses
import functools
import json
import logging
import os
import sys
from pathlib import Path

from . import feeds, service

KEY = "CHAIN_PATROL_API"  # the chainpatrol feed's API key, which systemd reads from /etc/livecapture/secrets.env


def _names(registry: dict, what: str):
    """An argparse type: comma-separated names from the registry, as the registry's entries in registry order."""

    def parse(value: str) -> dict:
        names = {n.strip() for n in value.split(",") if n.strip()}
        if unknown := sorted(names - set(registry)):
            raise argparse.ArgumentTypeError(f"unknown {what} {', '.join(unknown)}; valid: {', '.join(registry)}")
        return {n: entry for n, entry in registry.items() if n in names}

    return parse


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="livecapture")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="the capture service loop")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument(
        "--feeds", type=_names(feeds.PHISH_FEEDS, "feed"), required=True, metavar="NAMES",
        help=f"comma-separated phish feeds, empty for none, from {','.join(feeds.PHISH_FEEDS)}",
    )
    run.add_argument(
        "--benign", type=_names(feeds.BENIGN_LISTS, "benign list"), required=True, metavar="NAMES",
        help=f"comma-separated benign homepage lists, empty for none, from {','.join(feeds.BENIGN_LISTS)}",
    )
    status = commands.add_parser("status", help="print queue and capture counts as JSON")
    status.add_argument("--data", type=Path, required=True)
    once = commands.add_parser("once", help="capture one URL now and print the record path")
    once.add_argument("url")
    once.add_argument("--data", type=Path, required=True)
    once.add_argument("--label", choices=("phish", "benign"), default="benign")
    for command in (run, once):
        command.add_argument(
            "--holdings", choices=service.HOLDINGS, default="empty",
            help="the stub wallet's holdings: empty, fake, or split between the two by task id (default: empty)",
        )
    return parser


def main(argv=None) -> int:
    # Out of the environment first, so neither Playwright's driver nor Chromium inherits the key.
    key = os.environ.pop(KEY, None)
    cli = parser()
    args = cli.parse_args(argv)
    if args.command == "run" and "chainpatrol" in args.feeds:
        if not key:
            cli.error(f"the chainpatrol feed needs {KEY} in the environment")
        feed = args.feeds["chainpatrol"]
        args.feeds["chainpatrol"] = dataclasses.replace(feed, download=functools.partial(feed.download, key=key))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    args.data.mkdir(parents=True, exist_ok=True)
    if args.command == "status":
        print(json.dumps(service.status(args.data), indent=2, sort_keys=True))
        return 0
    if args.command == "run":
        return service.serve(args.data, phish_feeds=args.feeds, benign_lists=args.benign, holdings=args.holdings)
    record = service.once(args.data, args.url, args.label, args.holdings)
    print(record)
    return 0 if record else 1


if __name__ == "__main__":
    sys.exit(main())
