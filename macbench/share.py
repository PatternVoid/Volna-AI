"""Upload exactly the validated public fields to the fixed Volna endpoint."""
import hashlib
import http.client
import json
import re
import ssl

from . import consistency, schema

HOST = "volna.patternvo.id"
ROUTE = "/v1/results"
CHALLENGE = "/v1/challenge"
URL = "https://" + HOST + ROUTE


class Rejected(OSError):
    """Retrying the same request won't resolve this response."""


def encode(payload):
    schema.validate(payload)
    consistency.check(payload)
    raw = schema.canonical(payload)
    if len(raw)>8192:
        raise ValueError("Summary is too large")
    return raw


def load(path):
    def unique(pairs):
        d = dict(pairs)
        if len(d)!=len(pairs):
            raise ValueError("Duplicate JSON field")
        return d
    with path.open("rb") as src:
        raw=src.read(8193)
    if len(raw)>8192:
        raise ValueError("Choose share.json, not the full report")
    payload = json.loads(raw.decode("utf-8"),object_pairs_hook=unique)
    encode(payload)
    return payload


def _failure(status, raw):
    # Recognize a small set of server replies. Never echo a proxy error page.
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        data = None
    error = data.get("error") if isinstance(data, dict) else None
    if status == 429:
        if error == "review queue full":
            return OSError("HTTP 429, review queue full. Wait for space to become available")
        if error == "write limit":
            return OSError("HTTP 429, submission quota reached")
        return OSError("HTTP 429, too many requests")
    if status == 403 and error == "fresh upload ticket required":
        return OSError("HTTP 403, a new upload ticket is required")
    if status in (408, 425) or 500 <= status <= 599:
        return OSError(f"Receiver temporarily unavailable, HTTP {status}")
    if status in (400, 411, 413, 415, 422):
        return Rejected(f"Receiver rejected the report format or measurements, HTTP {status}")
    return Rejected(f"Receiver returned HTTP {status}. Check your benchmark version")


def _post(conn, route, body, ticket=None):
    # Never follow redirects, include local filenames or use cached credentials.
    headers = {"Content-Type":"application/json", "User-Agent":"VolnaMac/2"}
    if ticket is not None:
        headers["X-Volna-Ticket"] = ticket
    conn.request("POST", route, body, headers)
    response = conn.getresponse()
    raw = response.read(1025)
    if response.status not in ((200,) if ticket is None else (200,201)):
        raise _failure(response.status, raw)
    if len(raw) > 1024:
        raise OSError("Oversized response from the receiver")
    try:
        return response.status, json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise OSError("Invalid response from the receiver") from exc


def upload(payload):
    return _submit(encode(payload))


def upload_linux(payload):
    from .portable_reports import validate_linux
    validate_linux(payload)
    return _submit(schema.canonical(payload))


def _submit(raw):
    if len(raw) > 8192:
        raise ValueError("Summary is too large")
    key = hashlib.sha256(raw).hexdigest()
    conn = http.client.HTTPSConnection(HOST, timeout=15, context=ssl.create_default_context())
    try:
        request = json.dumps({"sha256":key}).encode("ascii")
        _, challenge = _post(conn, CHALLENGE, request)
        if (type(challenge) is not dict or set(challenge) != {"ticket"}
                or type(challenge["ticket"]) is not str
                or not re.fullmatch("[0-9a-f]{96}", challenge["ticket"])):
            raise OSError("Invalid upload ticket")
        status, result = _post(conn, ROUTE, raw, challenge["ticket"])
        if result != {"id":key}:
            raise OSError("Unexpected receipt from the receiver")
        return key,status==201
    finally:
        conn.close()
