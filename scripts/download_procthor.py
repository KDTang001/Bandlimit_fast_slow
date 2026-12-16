"""Acquire, verify, cache, and SFTP-sync the ProcTHOR-10K dataset.

Downloads `train.jsonl.gz`, `val.jsonl.gz`, and `test.jsonl.gz` from the public
GitHub raw mirror (`https://github.com/allenai/procthor-10k/raw/main/{split}.jsonl.gz`)
using Python stdlib (`urllib.request`, `gzip`, `json`), verifies archive and JSONL
integrity, optionally builds raster `.npz` pools via `maps.procthor_adapter`, and
optionally uploads `data/procthor-10k/` over SFTP (`paramiko`) with remote SHA-256
verification.

Credentials are never hardcoded; pass `--host`, `--user`, `--password` or set
`PROCTHOR_SFTP_HOST`, `PROCTHOR_SFTP_USER`, `PROCTHOR_SFTP_PASSWORD`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import posixpath
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_URL_TEMPLATE = "https://github.com/allenai/procthor-10k/raw/main/{split}.jsonl.gz"
DEFAULT_SPLITS = ("train", "val", "test")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_split(
    split: str,
    data_dir: Path,
    url_template: str = DEFAULT_URL_TEMPLATE,
    force: bool = False,
    timeout_s: int = 120,
) -> Path:
    """Download `{split}.jsonl.gz` atomically into `data_dir`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / f"{split}.jsonl.gz"
    if out_path.is_file() and out_path.stat().st_size > 0 and not force:
        print(f"[download] {split}: using existing {out_path} ({out_path.stat().st_size:,} bytes)")
        return out_path

    url = url_template.format(split=split)
    tmp_path = data_dir / f"{split}.jsonl.gz.part"
    print(f"[download] {split}: fetching {url} -> {out_path}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "BandlimitFastSlow-ProcTHOR-Downloader/1.0"},
    )
    total_written = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(tmp_path, "wb") as out_f:
        while True:
            buf = resp.read(1024 * 256)
            if not buf:
                break
            out_f.write(buf)
            total_written += len(buf)
    os.replace(tmp_path, out_path)
    print(f"[download] {split}: downloaded {total_written:,} bytes")
    return out_path


def verify_jsonl_gz(path: Path) -> Dict[str, object]:
    """Stream-decompress and validate every JSONL house record in `{split}.jsonl.gz`."""
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty archive: {path}")

    house_count = 0
    rooms_ge_4 = 0
    rooms_ge_6 = 0
    required_keys = {"rooms", "walls", "doors"}

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if not isinstance(obj, dict) or not required_keys.issubset(obj.keys()):
                raise ValueError(
                    f"{path.name}:{line_no}: expected dict containing {sorted(required_keys)}"
                )
            house_count += 1
            n_rooms = len(obj.get("rooms", []))
            if n_rooms >= 4:
                rooms_ge_4 += 1
            if n_rooms >= 6:
                rooms_ge_6 += 1

    if house_count == 0:
        raise ValueError(f"{path.name}: archive decoded 0 houses")

    digest = sha256_file(path)
    size_bytes = path.stat().st_size
    info = {
        "file": path.name,
        "size_bytes": size_bytes,
        "sha256": digest,
        "house_count": house_count,
        "rooms_ge_4": rooms_ge_4,
        "rooms_ge_6": rooms_ge_6,
    }
    print(
        f"[verify] {path.name}: {house_count} houses "
        f"(>=4 rooms: {rooms_ge_4}, >=6 rooms: {rooms_ge_6}), "
        f"{size_bytes:,} bytes, sha256={digest[:12]}..."
    )
    return info


def build_npz_caches(
    data_dir: Path,
    cache_dir: Path,
    train_limit: int = 120,
    val_limit: int = 32,
    test_limit: int = 32,
    seed: int = 0,
    force_rebuild: bool = False,
) -> Dict[str, int]:
    """Build pre-rasterized `.npz` pools for train (>=100), val (>=24), and test (>=24)."""
    from maps.procthor_adapter import load_procthor_pool

    cache_dir.mkdir(parents=True, exist_ok=True)
    specs: List[Tuple[str, int, int]] = [
        ("train", 4, train_limit),
        ("val", 6, val_limit),
        ("test", 6, test_limit),
    ]
    counts: Dict[str, int] = {}
    for split, min_rooms, limit in specs:
        jsonl_path = data_dir / f"{split}.jsonl.gz"
        if not jsonl_path.is_file():
            print(f"[cache] skipping {split}: {jsonl_path} not present")
            continue
        pool = load_procthor_pool(
            split=split,
            min_rooms=min_rooms,
            limit=limit,
            cache_dir=str(cache_dir),
            data_dir=str(data_dir),
            seed=seed,
            force_rebuild=force_rebuild,
        )
        counts[split] = len(pool)
        n_small = sum(1 for b in pool if b.map_h == 500)
        n_large = sum(1 for b in pool if b.map_h == 800)
        print(
            f"[cache] {split}: cached {len(pool)} houses (min_rooms>={min_rooms}, "
            f"500x500={n_small}, 800x800={n_large})"
        )
    return counts


def _sftp_mkdir_p(sftp, remote_dir: str) -> None:
    parts = remote_dir.strip("/").split("/")
    cur = "/" if remote_dir.startswith("/") else ""
    for part in parts:
        if not part:
            continue
        cur = posixpath.join(cur, part) if cur else part
        try:
            sftp.stat(cur)
        except IOError:
            sftp.mkdir(cur)


def _sha256_prefix(path: Path, n_bytes: int, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    remaining = int(n_bytes)
    with open(path, "rb") as f:
        while remaining > 0:
            chunk = f.read(min(chunk_size, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()


def upload_directory_sftp(
    local_data_dir: Path,
    local_cache_dir: Path,
    host: str,
    port: int,
    user: str,
    password: Optional[str],
    remote_dir: str,
) -> None:
    """Upload `*.jsonl.gz` and `cache/` to remote server via SFTP and verify SHA-256."""
    import paramiko

    files_to_upload: List[Tuple[Path, str]] = []
    for p in sorted(local_data_dir.glob("*.jsonl.gz")):
        if p.is_file():
            files_to_upload.append((p, posixpath.join(remote_dir, p.name)))

    if local_cache_dir.is_dir():
        for dirpath, _, filenames in os.walk(local_cache_dir):
            for fname in sorted(filenames):
                lp = Path(dirpath) / fname
                rel = lp.relative_to(local_data_dir).as_posix()
                files_to_upload.append((lp, posixpath.join(remote_dir, rel)))

    if not files_to_upload:
        print("[sftp] nothing to upload", flush=True)
        return

    # Upload small cache & val/test files first, large train archive last
    files_to_upload.sort(key=lambda item: item[0].stat().st_size)

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(hostname=host, port=port, username=user, password=password, timeout=30)
    transport = client.get_transport()
    if transport is not None:
        transport.set_keepalive(20)
    try:
        sftp = client.open_sftp()
        _sftp_mkdir_p(sftp, remote_dir)

        for local_path, remote_path in files_to_upload:
            _sftp_mkdir_p(sftp, posixpath.dirname(remote_path))
            local_size = local_path.stat().st_size
            local_sha = sha256_file(local_path)

            # Skip upload if remote already matches size + SHA-256
            remote_matches = False
            try:
                st = sftp.stat(remote_path)
                if st.st_size == local_size:
                    _, out, _ = client.exec_command(f'sha256sum "{remote_path}"')
                    remote_line = out.read().decode("utf-8", errors="replace").strip()
                    if remote_line.startswith(local_sha):
                        remote_matches = True
            except IOError:
                pass

            if remote_matches:
                print(f"[sftp] up-to-date: {remote_path} ({local_size:,} bytes)", flush=True)
                continue

            remote_tmp = f"{remote_path}.part"
            resume_offset = 0
            try:
                part_st = sftp.stat(remote_tmp)
                if 0 < part_st.st_size < local_size:
                    _, pout, _ = client.exec_command(f'head -c {part_st.st_size} "{remote_tmp}" | sha256sum')
                    if pout.channel.recv_exit_status() == 0:
                        r_prefix = pout.read().decode("utf-8", errors="replace").strip()
                        l_prefix = _sha256_prefix(local_path, part_st.st_size)
                        if r_prefix.startswith(l_prefix):
                            resume_offset = int(part_st.st_size)
            except IOError:
                pass

            if resume_offset > 0:
                print(
                    f"[sftp] resuming {local_path.name} from {resume_offset:,}/{local_size:,} bytes -> {remote_path}",
                    flush=True,
                )
                mode = "r+b"
            else:
                print(
                    f"[sftp] uploading {local_path.name} ({local_size:,} bytes) -> {remote_path}",
                    flush=True,
                )
                mode = "wb"

            sent = resume_offset
            next_report = resume_offset + 1024 * 1024
            with open(local_path, "rb") as lf, sftp.open(remote_tmp, mode) as rf:
                rf.set_pipelined(True)
                if resume_offset > 0:
                    lf.seek(resume_offset)
                    rf.seek(resume_offset)
                while True:
                    chunk = lf.read(128 * 1024)
                    if not chunk:
                        break
                    rf.write(chunk)
                    sent += len(chunk)
                    if local_size > 2 * 1024 * 1024 and sent >= next_report:
                        pct = 100.0 * sent / local_size
                        print(f"[sftp]   {local_path.name}: {sent:,}/{local_size:,} ({pct:.1f}%)", flush=True)
                        next_report = sent + 1024 * 1024

            try:
                sftp.remove(remote_path)
            except IOError:
                pass
            sftp.rename(remote_tmp, remote_path)

            _, out, err = client.exec_command(f'sha256sum "{remote_path}"')
            rc = out.channel.recv_exit_status()
            remote_sha_out = out.read().decode("utf-8", errors="replace").strip()
            remote_err = err.read().decode("utf-8", errors="replace").strip()
            if rc != 0 or not remote_sha_out.startswith(local_sha):
                raise RuntimeError(
                    f"Remote SHA-256 mismatch for {remote_path}: "
                    f"expected={local_sha}, got={remote_sha_out!r}, err={remote_err!r}"
                )
            print(f"[sftp] verified {remote_path} sha256={local_sha[:12]}...", flush=True)
        sftp.close()
    finally:
        client.close()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, verify, raster-cache, and SFTP-upload ProcTHOR-10K."
    )
    parser.add_argument("--data-dir", type=str, default=str(_PROJECT_ROOT / "data" / "procthor-10k"))
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument("--url-template", type=str, default=DEFAULT_URL_TEMPLATE)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("--force-rebuild-cache", action="store_true")
    parser.add_argument("--train-limit", type=int, default=120)
    parser.add_argument("--val-limit", type=int, default=32)
    parser.add_argument("--test-limit", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)

    # SFTP arguments (read from env vars by default; never hardcoded)
    parser.add_argument("--host", type=str, default=os.environ.get("PROCTHOR_SFTP_HOST", ""))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PROCTHOR_SFTP_PORT", "22")))
    parser.add_argument("--user", type=str, default=os.environ.get("PROCTHOR_SFTP_USER", ""))
    parser.add_argument("--password", type=str, default=os.environ.get("PROCTHOR_SFTP_PASSWORD", ""))
    parser.add_argument(
        "--remote-dir",
        type=str,
        default=os.environ.get("PROCTHOR_SFTP_REMOTE_DIR", "/home/user/Bandlimit_fast_slow/data/procthor-10k"),
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (data_dir / "cache")

    for split in args.splits:
        archive_path = data_dir / f"{split}.jsonl.gz"
        if not args.skip_download:
            archive_path = download_split(
                split=split,
                data_dir=data_dir,
                url_template=args.url_template,
                force=args.force_download,
            )
        verify_jsonl_gz(archive_path)

    if not args.skip_cache:
        build_npz_caches(
            data_dir=data_dir,
            cache_dir=cache_dir,
            train_limit=args.train_limit,
            val_limit=args.val_limit,
            test_limit=args.test_limit,
            seed=args.seed,
            force_rebuild=args.force_rebuild_cache,
        )

    if args.host and args.user:
        upload_directory_sftp(
            local_data_dir=data_dir,
            local_cache_dir=cache_dir,
            host=args.host,
            port=args.port,
            user=args.user,
            password=args.password or None,
            remote_dir=args.remote_dir,
        )
    else:
        print("[sftp] skipped (pass --host and --user or set PROCTHOR_SFTP_HOST / PROCTHOR_SFTP_USER)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
