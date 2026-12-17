"""Resolve YAML inheritance and apply command line overrides in order."""
from pathlib import Path
import re

try:
    import yaml
except ImportError as exc:
    raise ImportError("Install PyYAML to read StageCrystal configurations") from exc


def dump_config(cfg):
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


def _merge(base, patch):
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _read(path, stack):
    path = path.resolve()
    if path in stack:
        raise ValueError(f"Circular extends: {path}")
    source = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    parents = source.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    result = {}
    for parent in parents:
        # A scoped parent imports just the named sections, e.g. an architecture.
        if isinstance(parent, dict):
            sections = _read(path.parent / parent["path"], (*stack, path))
            _merge(result, {key: sections[key] for key in parent["only"]})
        else:
            _merge(result, _read(path.parent / parent, (*stack, path)))
    return _merge(result, source)


def load_config(path, overrides=()):
    cfg = _read(Path(path), ())
    for assignment in overrides:
        key, sep, raw = assignment.partition("=")
        if not sep or not all(key.split(".")):
            raise ValueError(f"Expected key=value, got {assignment!r}")
        *parents, leaf = key.split(".")
        node = cfg
        for part in parents:
            node = node[part]
        if leaf not in node:
            raise KeyError(f"Unknown setting {key}")
        # YAML 1.1 treats an exponent without a decimal point as a string.
        node[leaf] = float(raw) if re.fullmatch(r"[+-]?\d+[eE][+-]?\d+", raw) else yaml.safe_load(raw)
    return cfg


def save_config(cfg, directory):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "resolved_config.yaml").write_text(dump_config(cfg), encoding="utf-8")
