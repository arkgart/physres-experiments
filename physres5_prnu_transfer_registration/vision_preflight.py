#!/usr/bin/env python3
"""Non-downloading preflight for the locked PHYSRES5 VISION URL manifest.

The program validates the exact 240-row manifest, issues an ordinary HEAD and
a zero-body-consumption GET with ``Range: bytes=0-0`` for every media URL, and
records the resulting status, resolved URL, and provenance-relevant headers.
It never reads, writes, decodes, or hashes a media response body.  In
particular, a server that ignores Range and replies 200 is closed immediately
and marked unsafe; no payload is saved.

This version deliberately has no download flag or download function.  A later
downloader would have to be a separately reviewed change, and must consume a
successful preflight artifact while independently enforcing the locked byte
cap and payload hashes.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "locked_config.json"
DEFAULT_OUTPUT = ROOT / "artifacts" / "vision_preflight.json"
LOCKED_CAP_BYTES = 8 * 1024**3
LOCKED_MANIFEST_SHA256 = "8cb5e751ff5822534b37a12bc7c1bccb2af2f8366176278039a4aec0aa8e5dca"
LOCKED_OFFICIAL_HOST = "lesc.dinfo.unifi.it"
EXPECTED_ROWS = 240
EXPECTED_DEVICE_IDS = {f"D{number:02d}" for number in range(1, 21)}
EXPECTED_PER_DEVICE = {
    "image_reference_flat": 5,
    "image_query_natural": 4,
    "video_native_indoor_panrot": 1,
    "video_whatsapp_indoor_panrot": 1,
    "video_youtube_indoor_panrot": 1,
}
REQUIRED_COLUMNS = ("device", "role", "filename", "url", "bytes", "sha256")
USER_AGENT = "PHYSRES5-VISION-preflight/1.0 (headers-only; no-media-download)"
TERMS_URL = "https://lesc.dinfo.unifi.it/VISION/"
CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
RECORDED_HEADERS = (
    "accept-ranges",
    "cache-control",
    "content-disposition",
    "content-length",
    "content-range",
    "content-type",
    "date",
    "etag",
    "expires",
    "last-modified",
    "location",
    "server",
    "vary",
)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_positive_integer(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value.strip())
    except (AttributeError, TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def snapshot_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    if headers is None:
        return {}
    lowered = {str(key).lower(): str(value).strip() for key, value in headers.items()}
    return {key: lowered[key] for key in RECORDED_HEADERS if key in lowered}


def safe_url(url: str, expected_host: str | None = None) -> urllib.parse.SplitResult:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"only HTTPS URLs are allowed: {url}")
    if not parsed.hostname or parsed.username or parsed.password:
        raise ValueError(f"URL host/credentials are invalid: {url}")
    if parsed.fragment:
        raise ValueError(f"URL fragments are not allowed: {url}")
    if expected_host and parsed.hostname.lower() != expected_host.lower():
        raise ValueError(f"unexpected manifest host {parsed.hostname!r}; expected {expected_host!r}")
    return parsed


def request_headers_only(
    url: str,
    *,
    method: str,
    timeout: float,
    extra_headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Open a request, capture response metadata, and close without body reads."""

    headers = {
        "User-Agent": USER_AGENT,
        "Accept-Encoding": "identity",
        "Connection": "close",
    }
    if extra_headers:
        headers.update(extra_headers)
    request = urllib.request.Request(url, headers=headers, method=method)
    result: dict[str, Any] = {
        "attempted": True,
        "request_method": method,
        "request_headers": dict(extra_headers or {}),
        "body_read_bytes": 0,
        "body_saved": False,
    }
    response: Any = None
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
        result.update(
            {
                "status": int(response.status),
                "reason": str(getattr(response, "reason", "")),
                "resolved_url": str(response.geturl()),
                "headers": snapshot_headers(response.headers),
                "error": None,
            }
        )
    except urllib.error.HTTPError as error:
        response = error
        result.update(
            {
                "status": int(error.code),
                "reason": str(error.reason),
                "resolved_url": str(error.geturl()),
                "headers": snapshot_headers(error.headers),
                "error": f"HTTPError: {error.code} {error.reason}",
            }
        )
    except (OSError, urllib.error.URLError, ValueError) as error:
        result.update(
            {
                "status": None,
                "reason": None,
                "resolved_url": None,
                "headers": {},
                "error": f"{type(error).__name__}: {error}",
            }
        )
    finally:
        if response is not None:
            response.close()
    return result


def range_total(headers: Mapping[str, str]) -> tuple[int | None, str | None]:
    raw = headers.get("content-range")
    if not raw:
        return None, "Content-Range is absent"
    match = CONTENT_RANGE_RE.fullmatch(raw.strip())
    if not match:
        return None, f"malformed Content-Range: {raw!r}"
    first, last, total = match.groups()
    if (int(first), int(last)) != (0, 0):
        return None, f"unexpected returned range {first}-{last}"
    if total == "*":
        return None, "Content-Range total is unknown"
    return int(total), None


def content_type_matches_role(role: str, content_type: str | None) -> bool | None:
    if not content_type:
        return None
    media_type = content_type.split(";", 1)[0].strip().lower()
    if role.startswith("image_"):
        return media_type.startswith("image/")
    if role.startswith("video_"):
        return media_type.startswith("video/") or media_type in {
            "application/octet-stream",
            "application/mp4",
        }
    return False


def inspect_media_row(row_number: int, row: Mapping[str, str], timeout: float) -> dict[str, Any]:
    url = row["url"]
    head = request_headers_only(url, method="HEAD", timeout=timeout)
    # The response object is closed immediately after headers.  No call to
    # response.read() exists in this media path, including when Range is ignored.
    ranged = request_headers_only(
        url,
        method="GET",
        timeout=timeout,
        extra_headers={"Range": "bytes=0-0"},
    )

    head_length = parse_positive_integer(head.get("headers", {}).get("content-length"))
    total_from_range, content_range_error = range_total(ranged.get("headers", {}))
    ranged_status = ranged.get("status")
    range_honored = ranged_status == 206 and content_range_error is None
    range_ignored = ranged_status == 200
    size_conflict = (
        head_length is not None
        and total_from_range is not None
        and head_length != total_from_range
    )
    effective_length = total_from_range if total_from_range is not None else head_length
    head_type = head.get("headers", {}).get("content-type")
    range_type = ranged.get("headers", {}).get("content-type")
    effective_type = range_type or head_type

    resolved_candidates = [
        value for value in (head.get("resolved_url"), ranged.get("resolved_url")) if value
    ]
    resolved_host_changed = False
    resolved_scheme_changed = False
    for resolved in resolved_candidates:
        original_parts = urllib.parse.urlsplit(url)
        resolved_parts = urllib.parse.urlsplit(resolved)
        resolved_host_changed |= resolved_parts.hostname != original_parts.hostname
        resolved_scheme_changed |= resolved_parts.scheme.lower() != "https"

    problems: list[str] = []
    if head.get("status") is None or not 200 <= int(head["status"]) < 400:
        problems.append("HEAD did not return a successful/redirection-resolved status")
    if not range_honored:
        if range_ignored:
            problems.append("server ignored Range and returned 200; response was closed without a body read")
        else:
            problems.append(content_range_error or "one-byte Range probe was not honored")
    if size_conflict:
        problems.append("HEAD Content-Length conflicts with Content-Range total")
    if effective_length is None:
        problems.append("full media size is unknown")
    type_match = content_type_matches_role(row["role"], effective_type)
    if type_match is False:
        problems.append("Content-Type does not match manifest role")
    if resolved_scheme_changed:
        problems.append("redirect left HTTPS")
    if resolved_host_changed:
        problems.append("redirect left the checksum-pinned official VISION host")

    manifest_bytes = parse_positive_integer(row.get("bytes"))
    if manifest_bytes is not None and effective_length is not None and manifest_bytes != effective_length:
        problems.append("published manifest byte count conflicts with live server size")

    return {
        "row_number": row_number,
        "device": row["device"],
        "role": row["role"],
        "filename": row["filename"],
        "url": url,
        "manifest_bytes": manifest_bytes,
        "manifest_sha256": row.get("sha256"),
        "head": head,
        "range_probe": ranged,
        "assessment": {
            "range_honored": range_honored,
            "range_ignored": range_ignored,
            "head_content_length": head_length,
            "content_range_total": total_from_range,
            "effective_content_length": effective_length,
            "size_conflict": size_conflict,
            "content_type_matches_role": type_match,
            "resolved_host_changed": resolved_host_changed,
            "resolved_scheme_changed": resolved_scheme_changed,
            "problems": problems,
            "preflight_ok": not problems,
        },
    }


def load_locked_inputs(config_path: Path) -> tuple[dict[str, Any], Path, str]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    vision = config.get("vision_arm")
    if not isinstance(vision, dict):
        raise RuntimeError("locked configuration has no vision_arm object")
    cap = vision.get("download_cap_bytes")
    if cap != LOCKED_CAP_BYTES:
        raise RuntimeError(f"locked VISION cap must be exactly {LOCKED_CAP_BYTES}, found {cap!r}")
    manifest_path = Path(str(vision.get("candidate_manifest", ""))).expanduser().resolve()
    if not manifest_path.is_file():
        raise RuntimeError(f"locked VISION manifest does not exist: {manifest_path}")
    status = str(vision.get("status", ""))
    if status != "RUN_ONLY_IF_OFFICIAL_PAYLOAD_SERVER_IS_REACHABLE_AND_MEDIA_TERMS_ARE_CLEAR":
        raise RuntimeError(f"unexpected locked VISION status: {status!r}")
    return config, manifest_path, sha256_file(config_path)


def validate_manifest(manifest_path: Path) -> list[dict[str, str]]:
    actual_manifest_sha256 = sha256_file(manifest_path)
    if actual_manifest_sha256 != LOCKED_MANIFEST_SHA256:
        raise RuntimeError(
            f"VISION manifest checksum mismatch: {actual_manifest_sha256} != {LOCKED_MANIFEST_SHA256}"
        )
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise RuntimeError("VISION manifest has no header")
        missing = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise RuntimeError(f"VISION manifest is missing columns: {missing}")
        rows = [{key: (value or "").strip() for key, value in row.items()} for row in reader]

    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(f"VISION manifest must contain {EXPECTED_ROWS} rows, found {len(rows)}")
    if any(not row[column] for row in rows for column in ("device", "role", "filename", "url")):
        raise RuntimeError("VISION manifest has an empty required identity field")

    urls = [row["url"] for row in rows]
    if len(urls) != len(set(urls)):
        raise RuntimeError("VISION manifest contains duplicate URLs")
    filenames = [row["filename"] for row in rows]
    if len(filenames) != len(set(filenames)):
        raise RuntimeError("VISION manifest contains duplicate filenames")

    first_host = safe_url(rows[0]["url"], expected_host=LOCKED_OFFICIAL_HOST).hostname
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    seen_devices: set[str] = set()
    for row in rows:
        parsed = safe_url(row["url"], expected_host=first_host)
        device_id = row["device"].split("_", 1)[0]
        if device_id not in EXPECTED_DEVICE_IDS:
            raise RuntimeError(f"unexpected device identifier: {row['device']!r}")
        if row["role"] not in EXPECTED_PER_DEVICE:
            raise RuntimeError(f"unexpected VISION role: {row['role']!r}")
        if urllib.parse.unquote(Path(parsed.path).name) != row["filename"]:
            raise RuntimeError(f"filename/URL mismatch for {row['filename']!r}")
        seen_devices.add(device_id)
        counts[device_id][row["role"]] += 1

    if seen_devices != EXPECTED_DEVICE_IDS:
        raise RuntimeError(
            f"device set mismatch: missing={sorted(EXPECTED_DEVICE_IDS - seen_devices)}, "
            f"extra={sorted(seen_devices - EXPECTED_DEVICE_IDS)}"
        )
    for device_id in sorted(EXPECTED_DEVICE_IDS):
        if dict(counts[device_id]) != EXPECTED_PER_DEVICE:
            raise RuntimeError(
                f"role counts for {device_id} are {dict(counts[device_id])}; "
                f"expected {EXPECTED_PER_DEVICE}"
            )
    return rows


def terms_record(terms_url: str, timeout: float, manifest_columns: Iterable[str]) -> dict[str, Any]:
    safe_url(terms_url)
    head = request_headers_only(terms_url, method="HEAD", timeout=timeout)
    return {
        "status": "AMBIGUOUS_REQUIRES_HUMAN_REVIEW",
        "terms_page_requested_url": terms_url,
        "terms_page_head": head,
        "manifest_has_explicit_license_or_terms_field": any(
            name.lower() in {"license", "licence", "terms", "media_terms"}
            for name in manifest_columns
        ),
        "reasons": [
            "The locked CSV supplies URLs but no explicit media-use license or terms field.",
            "A reachable landing page and citation request are not themselves a media-use grant.",
            "HEAD metadata cannot establish permission to download, retain, process, or redistribute media.",
        ],
        "human_resolution_required": [
            "Archive or checksum the exact terms text that applies to these payload URLs.",
            "Record reviewer, review time, permitted research uses, retention rules, and redistribution limits.",
            "Obtain any required institutional/privacy approval before acquiring face-containing media.",
        ],
        "terms_clear": False,
    }


def summarize(
    probes: list[dict[str, Any]], terms: dict[str, Any], cap_bytes: int, live_probed: bool
) -> tuple[dict[str, Any], list[str]]:
    lengths = [item["assessment"]["effective_content_length"] for item in probes]
    known_lengths = [int(value) for value in lengths if value is not None]
    known_total = sum(known_lengths)
    unknown_count = len(lengths) - len(known_lengths)
    over_cap = known_total > cap_bytes
    all_probe_ok = live_probed and all(item["assessment"]["preflight_ok"] for item in probes)
    within_cap = live_probed and unknown_count == 0 and not over_cap

    blockers: list[str] = []
    if not live_probed:
        blockers.append("complete live HEAD/range sweep was not run")
    if live_probed and not all_probe_ok:
        blockers.append("one or more media endpoints failed the locked preflight checks")
    if unknown_count:
        blockers.append(f"{unknown_count} media sizes are unknown; the 8 GiB cap is fail-closed")
    if over_cap:
        blockers.append(f"known projected payload bytes exceed the locked cap by {known_total - cap_bytes}")
    if not terms.get("terms_clear", False):
        blockers.append("media-use terms remain ambiguous and require documented human review")

    return (
        {
            "manifest_rows": len(probes),
            "head_success_count": sum(
                item["head"].get("status") is not None
                and 200 <= int(item["head"]["status"]) < 400
                for item in probes
            ),
            "range_honored_count": sum(item["assessment"]["range_honored"] for item in probes),
            "range_ignored_count": sum(item["assessment"]["range_ignored"] for item in probes),
            "preflight_ok_count": sum(item["assessment"]["preflight_ok"] for item in probes),
            "known_size_count": len(known_lengths),
            "unknown_size_count": unknown_count,
            "known_projected_payload_bytes": known_total,
            "locked_cap_bytes": cap_bytes,
            "remaining_bytes_if_all_sizes_known": cap_bytes - known_total if unknown_count == 0 else None,
            "known_total_exceeds_cap": over_cap,
            "projected_payload_within_locked_cap": within_cap,
            "live_probe_complete": live_probed,
            "download_authorized": False,
            "decision": "PREFLIGHT_RECORD_ONLY__DOWNLOAD_BLOCKED" if blockers else "PREFLIGHT_PASSED__NO_DOWNLOADER_IMPLEMENTED",
        },
        blockers,
    )


def write_json(path: Path | None, value: Any) -> None:
    encoded = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if path is None:
        sys.stdout.write(encoded)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    os.replace(temporary, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and HEAD/range-preflight the locked 240-row VISION manifest. "
            "No media body is read or saved, and this tool cannot download media."
        ),
        epilog=(
            "Safety: the range probe requests bytes=0-0, consumes zero response-body bytes, "
            "and closes immediately after headers. Terms remain blocked pending human review."
        ),
    )
    parser.add_argument(
        "--locked-config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"locked PHYSRES5 JSON (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"atomic JSON report path, or '-' for stdout (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--terms-url",
        default=TERMS_URL,
        help=f"official landing/terms page to HEAD and record (default: {TERMS_URL})",
    )
    parser.add_argument("--timeout", type=float, default=20.0, help="per-request timeout seconds")
    parser.add_argument("--workers", type=int, default=4, help="parallel media probes (1-8)")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="validate locked inputs and write a blocked report without network requests",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not 1 <= args.workers <= 8:
        raise SystemExit("--workers must be between 1 and 8")
    if not 0 < args.timeout <= 120:
        raise SystemExit("--timeout must be in (0, 120]")

    config_path = args.locked_config.expanduser().resolve()
    config, manifest_path, config_sha256 = load_locked_inputs(config_path)
    rows = validate_manifest(manifest_path)

    if args.validate_only:
        live_probe_complete = False
        probes = [
            {
                "row_number": number,
                "device": row["device"],
                "role": row["role"],
                "filename": row["filename"],
                "url": row["url"],
                "manifest_bytes": parse_positive_integer(row.get("bytes")),
                "manifest_sha256": row.get("sha256"),
                "head": {"attempted": False},
                "range_probe": {"attempted": False},
                "assessment": {
                    "range_honored": False,
                    "range_ignored": False,
                    "effective_content_length": None,
                    "preflight_ok": False,
                    "problems": ["live probe not run"],
                },
            }
            for number, row in enumerate(rows, start=2)
        ]
        terms = {
            "status": "AMBIGUOUS_NOT_PROBED",
            "terms_page_requested_url": args.terms_url,
            "terms_clear": False,
            "reasons": ["validate-only mode does not contact the terms page"],
        }
    else:
        sentinel = inspect_media_row(2, rows[0], args.timeout)
        sentinel_unreachable = (
            sentinel["head"].get("status") is None
            and sentinel["range_probe"].get("status") is None
        )
        if sentinel_unreachable:
            live_probe_complete = False
            probes = [sentinel]
            for number, row in enumerate(rows[1:], start=3):
                probes.append(
                    {
                        "row_number": number,
                        "device": row["device"],
                        "role": row["role"],
                        "filename": row["filename"],
                        "url": row["url"],
                        "manifest_bytes": parse_positive_integer(row.get("bytes")),
                        "manifest_sha256": row.get("sha256"),
                        "head": {"attempted": False},
                        "range_probe": {"attempted": False},
                        "assessment": {
                            "range_honored": False,
                            "range_ignored": False,
                            "effective_content_length": None,
                            "preflight_ok": False,
                            "problems": ["official-host sentinel was unreachable; sweep aborted"],
                        },
                    }
                )
            print("official-host sentinel unreachable; skipped remaining 239 media probes", file=sys.stderr)
        else:
            live_probe_complete = True
            probes = [sentinel]
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [
                    executor.submit(inspect_media_row, number, row, args.timeout)
                    for number, row in enumerate(rows[1:], start=3)
                ]
                for index, future in enumerate(futures, start=2):
                    probes.append(future.result())
                    print(f"preflight {index:03d}/{len(rows):03d}", file=sys.stderr, flush=True)
        terms = terms_record(args.terms_url, args.timeout, rows[0].keys())

    summary, blockers = summarize(probes, terms, LOCKED_CAP_BYTES, live_probe_complete)
    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_id": config.get("protocol_id"),
        "mode": "VALIDATE_ONLY" if args.validate_only else "LIVE_HEADERS_ONLY_PREFLIGHT",
        "safety_invariant": {
            "media_response_body_bytes_read": 0,
            "media_payloads_written": 0,
            "media_download_feature_present": False,
            "note": "GET Range responses are closed after headers; response.read is never called.",
        },
        "inputs": {
            "locked_config_path": str(config_path),
            "locked_config_sha256": config_sha256,
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "locked_manifest_sha256": LOCKED_MANIFEST_SHA256,
            "locked_official_host": LOCKED_OFFICIAL_HOST,
            "manifest_rows": len(rows),
        },
        "terms": terms,
        "summary": summary,
        "blockers": blockers,
        "media": probes,
    }
    output_path = None if args.output == "-" else Path(args.output).expanduser().resolve()
    write_json(output_path, report)
    if output_path is not None:
        print(f"report {output_path}", file=sys.stderr)
    print(f"decision {summary['decision']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
