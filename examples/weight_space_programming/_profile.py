"""Pinned scientific settings, independent of installation and machine paths."""

import json
from pathlib import Path

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())
