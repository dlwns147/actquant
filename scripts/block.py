"""block(text, name): the last ```<name> fenced YAML block of a model's answer, parsed (None when there is none)."""
from __future__ import annotations

import re

import yaml


def block(text: str, name: str):
    m = list(re.finditer(rf"```{name}\s*\n(.*?)```", text, re.S))
    if not m:
        return None
    try:
        return yaml.safe_load(m[-1].group(1))
    except yaml.YAMLError as e:
        raise SystemExit(f"bad ```{name} block: {e}")
