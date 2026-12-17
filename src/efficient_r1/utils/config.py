"""Load local experiment settings and encode the actual configuration deterministically."""

import math
from pathlib import Path
import re

import yaml

MAIN_TASKS = {"countdown_main": "countdown", "gsm8k_main": "gsm8k"}


class _ConfigLoader(yaml.SafeLoader):
    def compose_node(self, parent, index):
        # Aliases can make a single dotted override mutate a second section.
        if self.check_event(yaml.AliasEvent):
            raise ValueError("Use independent fields rather than YAML aliases in a run config")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key near line {node.start_mark.line + 1}")
        return mapping


def _check_values(value, path: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key or "." in key:
                raise ValueError(f"Expected a string key without dots at {path}")
            _check_values(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_values(item, f"{path}[{index}]")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite number at {path}")
    elif value is not None and not isinstance(value, (str, int, bool)):
        raise ValueError(f"Unsupported YAML value at {path}")


def read_yaml_mapping(path: Path) -> dict:
    """Read a local settings file without assuming it describes a training run."""
    config = yaml.load(path.read_text(encoding="utf-8"), Loader=_ConfigLoader)
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping at the top level")
    _check_values(config, "config")
    return config


def load_config(path: Path, overrides: list[str] | None = None) -> dict:
    config = read_yaml_mapping(path)
    for override in overrides or []:
        key, equals, raw = override.partition("=")
        if not equals or not raw.strip():
            raise ValueError(f"Use --set section.key=value, got {override!r}")
        parent = config
        *sections, leaf = key.split(".")
        for section in sections:
            if not isinstance(parent.get(section), dict):
                raise ValueError(f"Unknown config key: {key}")
            parent = parent[section]
        if leaf not in parent or isinstance(parent[leaf], dict):
            raise ValueError(f"Expected an existing config field: {key}")
        value = yaml.load(raw, Loader=_ConfigLoader)
        previous = parent[leaf]
        if isinstance(previous, float) and type(value) is int:
            value = float(value)
        if previous is not None and type(value) is not type(previous):
            raise ValueError(f"Wrong value type for {key}, expected {type(previous).__name__}")
        _check_values(value, key)
        parent[leaf] = value

    for section, field in (("data", "task"), ("algorithm", "name"), ("sampler", "name")):
        block = config.get(section)
        name = block.get(field) if isinstance(block, dict) else None
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", name):
            raise ValueError(f"Invalid or missing {section}.{field}")
    train = config.get("train")
    seed = train.get("seed") if isinstance(train, dict) else None
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("train.seed must be an integer from 0 to 4294967295")
    return config


def resolved_yaml(config: dict) -> bytes:
    return yaml.safe_dump(config, sort_keys=True, allow_unicode=True).encode("utf-8")
