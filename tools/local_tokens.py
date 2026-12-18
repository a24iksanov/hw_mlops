"""Create project-local bearer tokens without replacing existing credentials."""

import json
import os
import secrets
from pathlib import Path
from tempfile import NamedTemporaryFile

root = Path(__file__).resolve().parents[1]
destination = root / ".env.nimbusdesk"


def main() -> None:
    if destination.exists():
        return
    fixture = json.loads((root / "data/service_state.json").read_text(encoding="utf-8"))
    tokens = {person["user_id"]: secrets.token_urlsafe(32) for person in fixture["identities"]}
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root) as temporary:
        temporary.write(f"NIMBUSDESK_TOKENS='{json.dumps(tokens)}'\n")
        temporary.flush()
        try:
            os.link(temporary.name, destination)
        except FileExistsError:
            return
    print("Создан файл .env.nimbusdesk с локальными токенами")


if __name__ == "__main__":
    main()
