"""Upload trained LoRA adapters, ValueHead weights, and eval JSONs to Cloudflare R2 or AWS S3."""

from __future__ import annotations

import argparse
import configparser
import inspect
import os
from pathlib import Path
from typing import Any, Iterable, Optional

try:
    from transformers import TrainerCallback
except ImportError:  # pragma: no cover - allows pure-Python storage tests without transformers
    class TrainerCallback:  # type: ignore[no-redef]
        pass

# Exclude heavy optimizer/RNG checkpoints by default so adapter uploads stay compact (~150-320 MB).
DEFAULT_EXCLUDED_FILENAMES = frozenset(
    {
        "optimizer.pt",
        "scheduler.pt",
        "scaler.pt",
        "rng_state.pth",
        "training_args.bin",
    }
)


def parse_storage_uri(uri: str) -> tuple[str, str, str]:
    """Parse `r2://bucket/optional/prefix` or `s3://bucket/optional/prefix`."""
    cleaned = uri.strip()
    if "://" not in cleaned:
        raise ValueError(f"Expected storage URI starting with r2:// or s3://, got {uri!r}")
    scheme, rest = cleaned.split("://", 1)
    scheme = scheme.lower()
    if scheme not in ("r2", "s3"):
        raise ValueError(f"Unsupported storage scheme {scheme!r}; expected 'r2' or 's3'.")
    parts = [p for p in rest.split("/") if p]
    if not parts:
        raise ValueError(f"Storage URI missing bucket name: {uri!r}")
    bucket = parts[0]
    prefix = "/".join(parts[1:])
    return scheme, bucket, prefix


def _load_r2_credentials(require_account_id: bool = True) -> tuple[str, str, str]:
    """Load Cloudflare R2 (account_id, access_key_id, secret_access_key) from env or ~/.cloudflare."""
    cf_dir = Path.home() / ".cloudflare"
    account_id = os.environ.get("R2_ACCOUNT_ID", "").strip()
    if not account_id:
        acct_file = cf_dir / "accountid"
        if acct_file.exists():
            account_id = acct_file.read_text(encoding="utf-8").strip()

    access_key = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    if not (access_key and secret_key):
        creds_file = cf_dir / "r2.credentials"
        if creds_file.exists():
            cp = configparser.ConfigParser()
            cp.read(creds_file)
            if cp.sections():
                sec_name = "default" if "default" in cp else cp.sections()[0]
                sec = cp[sec_name]
                access_key = access_key or sec.get("aws_access_key_id", "").strip()
                secret_key = secret_key or sec.get("aws_secret_access_key", "").strip()

    if not (access_key and secret_key) or (require_account_id and not account_id):
        raise RuntimeError(
            "Cloudflare R2 credentials not found. Provide ~/.cloudflare/{accountid,r2.credentials} "
            "or R2_ACCOUNT_ID / R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY."
        )
    return account_id, access_key, secret_key


def _build_r2_boto_config() -> Any:
    """Disable boto3>=1.36 default CRC32 checksum headers that break Cloudflare R2 multipart uploads."""
    from botocore.config import Config

    cfg_kwargs: dict[str, Any] = {"signature_version": "s3v4"}
    params = inspect.signature(Config.__init__).parameters
    if "request_checksum_calculation" in params:
        cfg_kwargs["request_checksum_calculation"] = "when_required"
    if "response_checksum_validation" in params:
        cfg_kwargs["response_checksum_validation"] = "when_required"
    return Config(**cfg_kwargs)


def create_s3_client(scheme: str, endpoint_url: Optional[str] = None) -> Any:
    """Create a boto3 S3 client configured for Cloudflare R2 (`r2`) or AWS S3 (`s3`)."""
    import boto3

    if scheme == "r2":
        explicit_endpoint = endpoint_url or os.environ.get("R2_ENDPOINT_URL")
        account_id, access_key, secret_key = _load_r2_credentials(require_account_id=not explicit_endpoint)
        endpoint = explicit_endpoint or f"https://{account_id}.r2.cloudflarestorage.com"
        return boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name="auto",
            config=_build_r2_boto_config(),
        )

    kwargs: dict[str, Any] = {}
    ep = endpoint_url or os.environ.get("S3_ENDPOINT_URL")
    if ep:
        kwargs["endpoint_url"] = ep
    return boto3.client("s3", **kwargs)


def ensure_bucket(client: Any, bucket: str, scheme: str = "r2") -> None:
    """Create the target bucket if it does not already exist (safe for scoped tokens & races)."""
    from botocore.exceptions import ClientError

    try:
        client.head_bucket(Bucket=bucket)
        return
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in ("403", "AccessDenied"):
            # Scoped write-only tokens may lack HeadBucket permission even when the bucket exists.
            return
        if code not in ("404", "NoSuchBucket", "NotFound"):
            raise

    create_kwargs: dict[str, Any] = {"Bucket": bucket}
    region = getattr(client.meta, "region_name", None)
    if scheme == "s3" and region not in (None, "", "us-east-1", "auto"):
        create_kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
    try:
        client.create_bucket(**create_kwargs)
    except ClientError as exc:
        if str(exc.response.get("Error", {}).get("Code", "")) != "BucketAlreadyOwnedByYou":
            raise


def collect_adapter_files(local_dir: Path, include_optimizer: bool = False) -> list[Path]:
    """Collect adapter, ValueHead, and metadata files under `local_dir` (skipping nested checkpoint-* dirs)."""
    if not local_dir.is_dir():
        return []
    files: list[Path] = []
    for path in sorted(local_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(local_dir).parts
        # Skip nested HF Trainer checkpoint-* subdirectories when uploading the run root directory.
        if any(part.startswith("checkpoint-") for part in rel_parts[:-1]):
            continue
        if not include_optimizer and (
            path.name in DEFAULT_EXCLUDED_FILENAMES or path.name.startswith("rng_state")
        ):
            continue
        files.append(path)
    return files


def _join_key(*parts: str) -> str:
    return "/".join(p.strip("/") for p in parts if p and p.strip("/"))


def upload_adapter_dir(
    local_dir: str | Path,
    storage_uri: str,
    run_subpath: str,
    include_optimizer: bool = False,
    endpoint_url: Optional[str] = None,
) -> list[str]:
    """Upload adapter weights and metadata from `local_dir` to `<storage_uri>/<run_subpath>/`."""
    root = Path(local_dir)
    files = collect_adapter_files(root, include_optimizer=include_optimizer)
    if not files:
        return []

    scheme, bucket, prefix = parse_storage_uri(storage_uri)
    client = create_s3_client(scheme, endpoint_url=endpoint_url)
    ensure_bucket(client, bucket, scheme=scheme)

    uploaded: list[str] = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        key = _join_key(prefix, run_subpath, rel)
        client.upload_file(str(path), bucket, key)
        uploaded.append(f"{scheme}://{bucket}/{key}")
    return uploaded


def upload_file(
    local_path: str | Path,
    storage_uri: str,
    remote_relpath: str,
    endpoint_url: Optional[str] = None,
) -> str:
    """Upload a single file (e.g., eval JSON) to `<storage_uri>/<remote_relpath>`."""
    path = Path(local_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found for upload: {path}")
    scheme, bucket, prefix = parse_storage_uri(storage_uri)
    client = create_s3_client(scheme, endpoint_url=endpoint_url)
    ensure_bucket(client, bucket, scheme=scheme)
    key = _join_key(prefix, remote_relpath)
    client.upload_file(str(path), bucket, key)
    return f"{scheme}://{bucket}/{key}"


def download_dir(
    storage_uri: str,
    local_dir: str | Path,
    endpoint_url: Optional[str] = None,
) -> list[Path]:
    """Download all objects under `r2://bucket/prefix` or `s3://bucket/prefix` into `local_dir`."""
    scheme, bucket, prefix = parse_storage_uri(storage_uri)
    if not prefix:
        raise ValueError(f"Refusing to download entire bucket without a key prefix: {storage_uri!r}")
    client = create_s3_client(scheme, endpoint_url=endpoint_url)
    prefix_slash = prefix.rstrip("/") + "/"

    paginator = client.get_paginator("list_objects_v2")
    keys: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix_slash):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith("/"):
                keys.append(key)

    if not keys:
        raise FileNotFoundError(f"No checkpoint files found at {storage_uri!r}")

    dest_root = Path(local_dir)
    dest_root.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for key in sorted(keys):
        rel = key[len(prefix_slash) :]
        target = dest_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, key, str(target))
        downloaded.append(target)
    return downloaded


def resolve_checkpoint_path(
    checkpoint: str | Path,
    local_cache_dir: str | Path,
    endpoint_url: Optional[str] = None,
) -> str:
    """Resolve a local checkpoint directory or download an `r2://`/`s3://` checkpoint prefix."""
    spec = str(checkpoint).strip()
    if spec.startswith(("r2://", "s3://")):
        files = download_dir(spec, local_cache_dir, endpoint_url=endpoint_url)
        print(f"[dual-lora-ppo] Downloaded {len(files)} checkpoint files from {spec} -> {local_cache_dir}")
        return str(Path(local_cache_dir))
    path = Path(spec)
    if not path.is_dir():
        raise FileNotFoundError(f"Local checkpoint directory not found: {path}")
    return str(path)


class ObjectStorageUploadCallback(TrainerCallback):
    """Upload adapter-only snapshots to R2/S3 on every checkpoint save (non-fatal on transient errors)."""

    def __init__(self, storage_uri: str, run_name: str, include_optimizer: bool = False) -> None:
        self.storage_uri = storage_uri
        self.run_name = run_name
        self.include_optimizer = include_optimizer

    def on_save(self, args, state, control, **kwargs):
        if not getattr(state, "is_world_process_zero", True):
            return control
        ckpt_name = f"checkpoint-{state.global_step}"
        ckpt_dir = Path(args.output_dir) / ckpt_name
        if not ckpt_dir.is_dir():
            return control
        try:
            uploaded = upload_adapter_dir(
                ckpt_dir,
                self.storage_uri,
                run_subpath=f"{self.run_name}/checkpoints/{ckpt_name}",
                include_optimizer=self.include_optimizer,
            )
            print(
                f"[dual-lora-ppo] Uploaded {len(uploaded)} files for {ckpt_name} -> "
                f"{self.storage_uri.rstrip('/')}/{self.run_name}/checkpoints/{ckpt_name}"
            )
        except Exception as exc:
            print(f"[dual-lora-ppo] WARNING: Failed to upload {ckpt_name} to {self.storage_uri}: {exc}")
        return control


def _cli(argv: Optional[Iterable[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Upload adapter directory or file to Cloudflare R2 / S3.")
    parser.add_argument("--uri", required=True, help="Target URI, e.g. r2://dual-lora-ppo-adapters or s3://my-bucket/ppo")
    parser.add_argument("--src", required=True, help="Local file or directory to upload.")
    parser.add_argument("--dest", required=True, help="Remote relative path / prefix under --uri.")
    parser.add_argument("--include-optimizer", action="store_true", help="Include optimizer/scheduler/rng files.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    src_path = Path(args.src)
    if src_path.is_dir():
        uploaded = upload_adapter_dir(src_path, args.uri, args.dest, include_optimizer=args.include_optimizer)
        print(f"[dual-lora-ppo] Uploaded {len(uploaded)} files -> {args.uri.rstrip('/')}/{args.dest.strip('/')}")
    elif src_path.is_file():
        remote = upload_file(src_path, args.uri, args.dest)
        print(f"[dual-lora-ppo] Uploaded file -> {remote}")
    else:
        raise FileNotFoundError(f"Source path not found: {src_path}")


if __name__ == "__main__":
    _cli()
