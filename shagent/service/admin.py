"""Manage API keys.

python -m shagent.service.admin add-user NAME [--admin]   # prints the key once
python -m shagent.service.admin remove-user NAME
"""

from __future__ import annotations

import argparse

from sqlalchemy.exc import IntegrityError

from shagent.service.db import Database
from shagent.service.settings import Settings


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add-user")
    add.add_argument("name")
    add.add_argument("--admin", action="store_true")
    sub.add_parser("remove-user").add_argument("name")
    args = ap.parse_args()
    settings = Settings()
    settings.storage.mkdir(parents=True, exist_ok=True)
    db = Database(settings.db)
    if args.command == "add-user":
        try:
            print(db.add_user(args.name, args.admin))
        except IntegrityError:
            raise SystemExit(f"user {args.name!r} already exists") from None
    elif not db.remove_user(args.name):
        raise SystemExit(f"no user {args.name!r}")


if __name__ == "__main__":
    main()
