"""Judge endpoint contract shared by offline previews and provider clients."""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
from urllib.parse import urlsplit

ENDPOINT_ENV = {
    "openai": "OPENAI_BASE_URL",
    "anthropic": "ANTHROPIC_BASE_URL",
    "google": "GOOGLE_GEMINI_BASE_URL",
}
_DEFAULTS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "google": "https://generativelanguage.googleapis.com",
}
_INVALID = "invalid judge destination: use an absolute HTTP(S) base URL without credentials, query or fragment"


def resolve_endpoint(provider: str, base_url: str | None = None) -> str:
    """Pin one unambiguous base before SDK construction, preserving path bytes."""
    if provider == "google" and os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"true", "1"}:
        raise ValueError("Vertex AI is not a supported judge destination")
    if base_url is None:
        if provider not in _DEFAULTS:
            raise ValueError(_INVALID)
        base_url = os.environ.get(ENDPOINT_ENV[provider], _DEFAULTS[provider])
    if (not isinstance(base_url, str) or len(base_url) > 2048
            or not re.fullmatch(r"[!-~]+", base_url) or any(c in base_url for c in "?#\\")
            or re.search(r"%(?![0-9a-fA-F]{2})", base_url)):
        raise ValueError(_INVALID)
    try:
        parts = urlsplit(base_url)
        host = parts.hostname or ""
        port = parts.port
        if ":" in host:
            if not re.fullmatch(r"\[[a-fA-F0-9:.]+\](?::[0-9]+)?", parts.netloc):
                raise ValueError
            host = f"[{ipaddress.IPv6Address(host)}]"
        elif not re.fullmatch(r"[a-z0-9_.-]+", host):
            raise ValueError
        if (parts.scheme not in {"http", "https"} or parts.username is not None
                or parts.netloc.endswith(":") or port == 0 or "%" in parts.netloc
                or any(segment in {".", ".."} for segment in parts.path.split("/"))
                or not re.fullmatch(r"[a-zA-Z0-9._~!$&'()*+,=:@%/;-]*", parts.path)):
            raise ValueError
    except ValueError:
        # SDK and URL parser exceptions can include untrusted credential text.
        raise ValueError(_INVALID) from None
    authority = host if port in (None, 443 if parts.scheme == "https" else 80) else f"{host}:{port}"
    path = parts.path if parts.path.endswith("/") else parts.path + "/"
    return f"{parts.scheme}://{authority}{path}"


def endpoint_digest(endpoint: str) -> str:
    return hashlib.sha256(("judge-destination-v1\0" + endpoint).encode()).hexdigest()


def provider_destination(provider: object) -> str | None:
    """External providers declare their fixed base URL or an opaque SHA-256 binding."""
    digest = getattr(provider, "destination_fingerprint", None)
    if digest is not None:
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(_INVALID)
    if hasattr(provider, "base_url"):
        bound = endpoint_digest(resolve_endpoint("", str(provider.base_url)))
        if digest is not None and digest != bound:
            raise ValueError("conflicting judge destination bindings")
        return bound
    if digest is not None:
        return digest
    # Non-callable identity descriptors can still read legacy fingerprints.
    if callable(getattr(provider, "complete", None)) or hasattr(provider, "_client"):
        raise ValueError("routed judge provider requires a destination fingerprint")
    return None
