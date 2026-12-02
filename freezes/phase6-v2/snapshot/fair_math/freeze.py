"""Create and verify a content-addressed experiment freeze before evaluation."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.request import urlopen

from .prepare_data import digest, json_bytes
from .validation import ROOT, validate_schema


def local_path(value, root=ROOT):
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Freeze paths must stay inside the project")
    return path


def model_identity(config):
    if config["model"]["provider"] != "ollama":
        raise ValueError("The experiment freeze requires the local Ollama model")
    from .inference import OllamaProvider
    provider = OllamaProvider(**config.get("transport", {}))
    base = provider.url.removesuffix("/api/chat")
    with urlopen(base + "/api/tags", timeout=15) as response:
        models = json.load(response)["models"]
    matches = [m for m in models if m["name"] == config["model"]["model_id"]]
    if len(matches) != 1 or not matches[0].get("digest"):
        raise ValueError("Installed model identity is unavailable")
    with urlopen(base + "/api/version", timeout=15) as response:
        version = json.load(response)["version"]
    return {"name": matches[0]["name"], "digest": matches[0]["digest"], "ollama_version": version}


def config_payload(config):
    return {k: v for k, v in config.items() if k not in ("freeze_manifest", "freeze_manifest_sha256")}


def validation_files(root=ROOT):
    """Exact source/data/analysis inventory that must match completed validation."""
    files = set()
    for pattern in ("fair_math/*.py", "schemas/*.json", "tests/*.py", "data/processed/*.json*", "data/corruptions/*.json*"):
        files.update(root.glob(pattern))
    files.update(root / name for name in ("configs/dataset.json", "configs/analysis.json", "requirements.txt"))
    return {p.relative_to(root).as_posix(): digest(p.read_bytes()) for p in sorted(files)}


def verify_validation_inputs(evidence, root=ROOT):
    if evidence.get("validated_files_sha256") != validation_files(root):
        raise ValueError("Validation inputs changed or are incomplete; revalidate before freezing")


def verify_freeze(config, check_model=False, root=ROOT):
    if not config.get("frozen"):
        raise ValueError("Configuration is not frozen")
    path = local_path(config["freeze_manifest"], root)
    raw = path.read_bytes()
    if digest(raw) != config["freeze_manifest_sha256"]:
        raise ValueError("Freeze manifest checksum mismatch")
    manifest = json.loads(raw)
    if digest(json_bytes(config_payload(config))) != manifest["config_sha256"]:
        raise ValueError("Frozen experiment settings changed")
    for name, checksum in manifest["locked_files"].items():
        current = local_path(name, root)
        snapshot = local_path(str(path.parent.relative_to(root) / "snapshot" / name), root)
        if digest(current.read_bytes()) != checksum or digest(snapshot.read_bytes()) != checksum:
            raise ValueError(f"Frozen artifact changed: {name}")
    if check_model and model_identity(config) != manifest["model_identity"]:
        raise ValueError("Frozen Ollama model or server version changed")
    return manifest


def create_freeze(config, validation_path, output_dir, output_config):
    validation_path = local_path(validation_path)
    output_dir, output_config = local_path(output_dir), local_path(output_config)
    evidence = json.loads(validation_path.read_text(encoding="utf-8"))
    if evidence["status"] != "PASS" or evidence["source_config_sha256"] != digest(json_bytes(config)):
        raise ValueError("Passing validation for these exact settings is required")
    if config.get("frozen") or config["split"] != "development":
        raise ValueError("Freeze must originate from unfrozen development settings")
    if output_dir.exists() or output_config.exists():
        raise FileExistsError("Freeze artifacts must use new paths")
    # Checking report hashes alone does not bind the current code to the code
    # that passed validation. Reject changed, added, removed, or unlisted inputs.
    verify_validation_inputs(evidence)
    identity = model_identity(config)
    if identity != evidence["model_identity"]:
        raise ValueError("Model identity changed since development validation")
    frozen = copy.deepcopy(config)
    frozen["frozen"] = True
    files = {local_path(name) for name in evidence["validated_files_sha256"]}
    files.add(validation_path)
    files.update(local_path(name) for name in evidence["evidence_sha256"])
    for name, checksum in evidence["evidence_sha256"].items():
        if digest(local_path(name).read_bytes()) != checksum:
            raise ValueError(f"Validation evidence changed: {name}")
    output_dir.mkdir(parents=True)
    locked = {}
    for file in sorted(files):
        name = file.relative_to(ROOT).as_posix()
        raw = file.read_bytes()
        locked[name] = digest(raw)
        snapshot = output_dir / "snapshot" / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(raw)
    manifest = {"schema_version": "1.0", "created_at": datetime.now(timezone.utc).isoformat(),
                "config_sha256": digest(json_bytes(frozen)), "model_identity": identity,
                "validation_report": validation_path.relative_to(ROOT).as_posix(), "locked_files": locked,
                "held_out_inference_performed": False}
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_bytes(json_bytes(manifest))
    frozen["freeze_manifest"] = manifest_path.relative_to(ROOT).as_posix()
    frozen["freeze_manifest_sha256"] = digest(manifest_path.read_bytes())
    validate_schema(frozen, "experiment_config")
    output_config.write_bytes(json_bytes(frozen))
    (output_dir / "config.json").write_bytes(json_bytes(frozen))
    verify_freeze(frozen, check_model=True)
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--output-config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.verify:
        manifest = verify_freeze(config, check_model=True)
        print(json.dumps({"status": "PASS", "locked_files": len(manifest["locked_files"]), "model_identity": manifest["model_identity"]}, indent=2))
    else:
        if not all((args.validation, args.output_dir, args.output_config)):
            parser.error("Creation requires --validation, --output-dir, and --output-config")
        create_freeze(config, args.validation, args.output_dir, args.output_config)
        print(f"Frozen configuration: {args.output_config}")


if __name__ == "__main__":
    main()
