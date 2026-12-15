#!/usr/bin/env python3
"""Reads config/hey_nabu.yaml (with a profile applied) for the pipeline stages.

  pipeline_config.py <profile> get <dotted.key>          print a value (lists: one item per line)
  pipeline_config.py <profile> dump <out.yaml>           write the merged config (for the record)
  pipeline_config.py <profile> render-training <run_dir> <data_dir>
        write <run_dir>/training_parameters.yaml in upstream's schema, absolute paths,
        skipping feature sets with no *_mmap folders (e.g. no user recordings yet)
"""
import copy
import sys
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config" / "hey_nabu.yaml"


def deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(profile: str) -> dict:
    cfg = yaml.safe_load(CONFIG.read_text())
    profiles = cfg.pop("profiles", {})
    if profile != "full":
        if profile not in profiles:
            sys.exit(f"unknown profile {profile!r}; have: full, {', '.join(profiles)}")
        cfg = deep_merge(cfg, profiles[profile])
    cfg["profile"] = profile
    return cfg


def resolve_dir(features_dir: str, run_dir: Path, data_dir: Path) -> Path:
    if features_dir.startswith("data:"):
        return data_dir / features_dir[len("data:"):]
    return run_dir / features_dir


def has_mmaps(path: Path) -> bool:
    return path.is_dir() and any(path.glob("**/*_mmap"))


def render_training(cfg: dict, run_dir: Path, data_dir: Path) -> Path:
    train = copy.deepcopy(cfg["training"])
    train["train_dir"] = str(run_dir / train["train_dir"])
    kept = []
    for fs in train["features"]:
        name = fs.pop("name")
        path = resolve_dir(fs["features_dir"], run_dir, data_dir)
        if not has_mmaps(path):
            print(f"[config] skipping feature set {name!r}: no *_mmap under {path}", file=sys.stderr)
            continue
        fs["features_dir"] = str(path)
        kept.append(fs)
        print(f"[config] feature set {name!r}: {path} (sampling_weight={fs['sampling_weight']}, "
              f"penalty_weight={fs['penalty_weight']}, truth={fs['truth']})", file=sys.stderr)
    train["features"] = kept
    out = run_dir / "training_parameters.yaml"
    out.write_text(yaml.safe_dump(train, sort_keys=False))
    return out


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    profile, cmd, *rest = argv[1:]
    cfg = load(profile)
    if cmd == "get":
        value = cfg
        for part in rest[0].split("."):
            value = value[part]
        if isinstance(value, list):
            print("\n".join(str(v) for v in value))
        elif isinstance(value, bool):
            print("1" if value else "0")
        else:
            print(value)
    elif cmd == "dump":
        Path(rest[0]).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    elif cmd == "render-training":
        print(render_training(cfg, Path(rest[0]).resolve(), Path(rest[1]).resolve()))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
