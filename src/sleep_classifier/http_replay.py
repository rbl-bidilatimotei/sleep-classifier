import argparse
import hashlib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit

import httpx2 as httpx
import yaml

from sleep_classifier.bundle_loader import inspect_bundle
from sleep_classifier.bundle_publication import publish_directory
from sleep_classifier.bundle_validation import sha256_bytes, strict_json_loads
from sleep_classifier.http_replay_validation import SessionReplyValidator, load_replay_events

LOGGER = logging.getLogger(__name__)


class HTTPReplayError(Exception):
    """Expose a stable client error without sensor payloads or ownership credentials."""

    def __init__(self, code: str, report_path: Path | None = None) -> None:
        """Retain a safe error code and any published partial evidence.

        Args:
            code (str): Stable failure identifier.
            report_path (Path | None): Evidence retained after session mutation began.
        """
        super().__init__(code)
        self.code = code
        self.report_path = report_path


@dataclass(frozen=True)
class HTTPReplayConfig:
    """Resolve operator-selected HTTP, input, and evidence bounds."""

    base_url: str
    events_path: Path
    bundle_dir: Path
    output_dir: Path
    request_timeout_seconds: float
    max_events: int
    max_line_bytes: int
    max_response_bytes: int

    @classmethod
    def load(cls, path: Path) -> "HTTPReplayConfig":
        """Read exact supported settings and preserve bundle path components for integrity checks.

        Args:
            path (Path): Replay YAML with paths relative to its own directory.
        """
        path = path.resolve()
        try:
            settings = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (yaml.YAMLError, UnicodeError):
            raise ValueError("HTTP replay config is not valid YAML") from None
        if type(settings) is not dict or settings.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("HTTP replay config must contain exactly the documented settings")
        cls._validate_url(settings["base_url"])
        for name, upper in (("max_events", 10000), ("max_line_bytes", 65536),
                            ("max_response_bytes", 1048576)):
            if type(settings[name]) is not int or not 0 < settings[name] <= upper:
                raise ValueError(f"{name} must be a positive integer no greater than {upper}")
        timeout = settings["request_timeout_seconds"]
        if type(timeout) not in (int, float) or not 0 < timeout <= 60 or not math.isfinite(timeout):
            raise ValueError("request_timeout_seconds must be finite and between zero and sixty")
        for name in ("events_path", "bundle_dir", "output_dir"):
            if type(settings[name]) is not str or not settings[name].strip():
                raise ValueError(f"{name} must be a nonempty path string")
            settings[name] = path.parent / settings[name]
        settings["base_url"] = settings["base_url"].rstrip("/")
        return cls(**settings)


    @staticmethod
    def _validate_url(value: Any) -> None:
        """Accept only an explicit HTTP origin without credentials or URL-carried state.

        Args:
            value (Any): Operator-provided origin.
        """
        if type(value) is not str or any(character.isspace() for character in value):
            raise ValueError("base_url must be an HTTP origin")
        try:
            parsed = urlsplit(value)
            port = parsed.port
        except ValueError:
            raise ValueError("base_url must contain a valid host and port") from None
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or parsed.path not in {"", "/"} or parsed.query or parsed.fragment
                or (port is not None and not 0 < port <= 65535)):
            raise ValueError("base_url must contain only an HTTP scheme, host, and optional port")


class HTTPReplayExperiment:
    """Record one complete HTTP session without restoring a model or retrying mutations."""

    def __init__(self, config_path: Path) -> None:
        """Bind the operator's settings before any network operation.

        Args:
            config_path (Path): Exact HTTP replay configuration.
        """
        self.config_path = config_path.resolve()
        self.settings = HTTPReplayConfig.load(self.config_path)


    def run(self, transport: httpx.BaseTransport | None = None) -> Path:
        """Check readiness and atomically retain either completed or failed-session evidence.

        Args:
            transport (httpx.BaseTransport | None): Optional transport supplied by synthetic tests.
        """
        manifest, events, manifest_digest = self._preflight()
        with httpx.Client(base_url=self.settings.base_url,
                          timeout=self.settings.request_timeout_seconds, trust_env=False,
                          follow_redirects=False, headers={"Accept-Encoding": "identity"},
                          transport=transport) as client:
            readiness = self._request_json(client, "GET", "/readyz")
            if (type(readiness) is not dict or readiness.keys() != {"ready", "reason"}
                    or readiness["ready"] is not True or readiness["reason"] is not None):
                raise HTTPReplayError("service_not_ready")
            LOGGER.info("Service ready; replaying %d prevalidated events", len(events))
            self.settings.output_dir.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(
                prefix=".http-replay-", dir=self.settings.output_dir.parent,
            ) as tmp:
                staged = Path(tmp)
                report, failure = self._record_session(client, manifest, events, manifest_digest,
                                                       staged / "responses.jsonl")
                (staged / "report.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
                )
                publish_directory(staged, self.settings.output_dir)
        result = self.settings.output_dir / "report.json"
        if failure is not None:
            raise HTTPReplayError(failure, result)
        return result


    def _preflight(self) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
        """Reject unsafe destinations and invalid local evidence before contacting a service."""
        output = self.settings.output_dir
        if output.exists() or output.is_symlink():
            raise HTTPReplayError("output_exists")
        destination = output.resolve()
        bundle = self.settings.bundle_dir.resolve()
        source = self.settings.events_path.resolve()
        if (destination.is_relative_to(bundle) or bundle.is_relative_to(destination)
                or source.is_relative_to(destination) or destination.is_relative_to(source)):
            raise HTTPReplayError("unsafe_output_location")
        try:
            manifest = inspect_bundle(self.settings.bundle_dir)
            manifest_bytes = (self.settings.bundle_dir / "manifest.json").read_bytes()
            manifest_digest = sha256_bytes(manifest_bytes)
        except (ValueError, OSError):
            raise HTTPReplayError("expected_bundle_invalid") from None
        try:
            events = load_replay_events(self.settings.events_path, self.settings.max_events,
                                        self.settings.max_line_bytes)
        except (ValueError, OSError, RecursionError):
            raise HTTPReplayError("input_events_invalid") from None
        return manifest, events, manifest_digest


    def _request_json(
        self, client: httpx.Client, method: str, path: str,
        event: dict[str, Any] | None = None, headers: dict[str, str] | None = None,
    ) -> Any:
        """Decode one bounded JSON reply without redirects, retries, or reflected errors.

        Args:
            client (httpx.Client): Explicit transport with environment proxies disabled.
            method (str): HTTP operation.
            path (str): Fixed local API path.
            event (dict[str, Any] | None): Optional prevalidated event body.
            headers (dict[str, str] | None): Ownership and sequence headers held in memory.
        """
        content = None if event is None else json.dumps(event, allow_nan=False).encode("utf-8")
        try:
            with client.stream(method, path, content=content, headers=headers) as response:
                if 300 <= response.status_code < 400:
                    raise HTTPReplayError("redirect_rejected")
                encoding = response.headers.get("content-encoding", "identity")
                if encoding.strip().lower() != "identity":
                    raise HTTPReplayError("response_encoding_rejected")
                data = bytearray()
                for chunk in response.iter_bytes():
                    if len(data) + len(chunk) > self.settings.max_response_bytes:
                        raise HTTPReplayError("response_too_large")
                    data.extend(chunk)
                media_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
                if media_type.strip() != "application/json":
                    raise HTTPReplayError("response_content_type_invalid")
                try:
                    decoded = strict_json_loads(data.decode("utf-8"))
                except (ValueError, UnicodeError, RecursionError):
                    raise HTTPReplayError("response_json_invalid") from None
                if response.status_code != 200:
                    self._raise_status(path, response.status_code, decoded)
                return decoded
        except httpx.HTTPError:
            raise HTTPReplayError("http_transport_failed") from None


    @staticmethod
    def _raise_status(path: str, status: int, decoded: Any) -> None:
        """Map server status to a fixed error without retaining arbitrary response values.

        Args:
            path (str): Requested fixed API path.
            status (int): Server status code.
            decoded (Any): Bounded JSON used only for known readiness reasons.
        """
        if path == "/readyz" and status == 503 and type(decoded) is dict:
            reason = decoded.get("reason")
            if reason in ("no_bundle", "bundle_unavailable", "busy"):
                raise HTTPReplayError("not_ready_" + reason)
        if 300 <= status < 400:
            raise HTTPReplayError("redirect_rejected")
        raise HTTPReplayError("http_status_" + str(status))


    def _record_session(
        self, client: httpx.Client, manifest: dict[str, Any], events: list[dict[str, Any]],
        manifest_digest: str, responses_path: Path,
    ) -> tuple[dict[str, Any], str | None]:
        """Save validated token-free responses and retain partial evidence on mutation failures.

        Args:
            client (httpx.Client): Ready HTTP transport.
            manifest (dict[str, Any]): Client-inspected expected bundle metadata.
            events (list[dict[str, Any]]): Prevalidated bounded session inputs.
            manifest_digest (str): Original expected manifest hash.
            responses_path (Path): Private staging destination for protocol records.
        """
        validator = SessionReplyValidator(manifest, events)
        digest = hashlib.sha256()
        accepted = 0
        count = 0
        failure = None
        summary = None
        with responses_path.open("xb") as output:
            try:
                for sequence, event in enumerate(events):
                    headers = {"Content-Type": "application/json",
                               "X-Event-Sequence": str(sequence)}
                    if validator.token is not None:
                        headers["X-Session-Token"] = validator.token
                    reply = self._request_json(client, "POST", "/v1/events", event, headers)
                    records = validator.accept(event, sequence, reply)
                    for record in records:
                        data = (json.dumps(record, allow_nan=False) + "\n").encode("utf-8")
                        output.write(data)
                        digest.update(data)
                        count += 1
                    accepted += 1
                summary = validator.finish()
                if (inspect_bundle(self.settings.bundle_dir) != manifest
                        or sha256_bytes((self.settings.bundle_dir / "manifest.json").read_bytes())
                        != manifest_digest):
                    raise HTTPReplayError("expected_bundle_changed")
            except HTTPReplayError as error:
                failure = error.code
            except (ValueError, TypeError, KeyError, OSError, RecursionError):
                failure = "session_response_invalid"
        report = self._report(manifest, manifest_digest, events, accepted, count,
                              digest.hexdigest(), summary, failure)
        return report, failure


    def _report(
        self, manifest: dict[str, Any], manifest_digest: str, events: list[dict[str, Any]],
        accepted: int, count: int, responses_digest: str, summary: dict[str, Any] | None,
        failure: str | None,
    ) -> dict[str, Any]:
        """Describe client-observed identity and server-reported integrity without session tokens.

        Args:
            manifest (dict[str, Any]): Expected bundle observed locally by the client.
            manifest_digest (str): Client-inspected manifest hash.
            events (list[dict[str, Any]]): Parsed source events used for the replay.
            accepted (int): Events whose replies passed client validation.
            count (int): Validated records retained in the response file.
            responses_digest (str): Exact token-free response-file hash.
            summary (dict[str, Any] | None): Validated server completion claim.
            failure (str | None): Stable safe error for an interrupted session.
        """
        canonical = json.dumps(events, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return {"schema_version": "1.0.0", "status": "passed" if failure is None else "failed",
                "expected_manifest_sha256": manifest_digest, "bundle_id": manifest["bundle_id"],
                "checkpoint_sha256": manifest["files"]["checkpoint"]["sha256"],
                "expected_runtime": manifest["runtime"],
                "declared_device": manifest["runtime"]["validated_device"],
                "identity_scope": "advertised_bundle_and_checkpoint_only",
                "input_events_sha256": sha256_bytes(canonical.encode("utf-8")),
                "input_events": len(events), "accepted_events": accepted, "response_records": count,
                "responses_file": "responses.jsonl", "responses_sha256": responses_digest,
                "request_timeout_seconds": self.settings.request_timeout_seconds,
                "predicted_epochs": summary["predicted_epochs"] if summary else None,
                "skipped_epochs": summary["skipped_epochs"] if summary else None,
                "server_reported_integrity": summary["integrity"] if summary else None,
                "error": failure, "automatic_retries": 0,
                "failed_event_sequence": accepted if failure and accepted < len(events) else None,
                "observed_bundle_match": accepted > 0,
                "observed_checkpoint_match": accepted > 0}


def main(argv: list[str] | None = None) -> None:
    """Run one explicitly requested HTTP session and retain its acceptance evidence.

    Args:
        argv (list[str] | None): Optional arguments, defaulting to process arguments.
    """
    parser = argparse.ArgumentParser(description="Replay a bounded session through the HTTP API")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        report = HTTPReplayExperiment(args.config).run()
    except HTTPReplayError as error:
        LOGGER.error("HTTP replay failed: %s; retained report: %s", error.code, error.report_path)
        raise SystemExit(1) from None
    except (ValueError, OSError):
        LOGGER.error("HTTP replay configuration or local evidence is invalid")
        raise SystemExit(1) from None
    LOGGER.info("HTTP session acceptance report saved: %s", report)


if __name__ == "__main__":
    main()
