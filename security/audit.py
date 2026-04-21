"""
Audit logging helpers that preserve existing log format (message strings only).
"""

import logging


def audit_event(logger: logging.Logger, message: str) -> None:
    """
    Emit a security-relevant audit event using the caller's logger.
    Prefix with 'AUDIT:' to keep consistency without altering log format structure.
    """
    logger.info(f"AUDIT: {message}")


def audit_login_success(logger: logging.Logger, user_id: str) -> None:
    audit_event(logger, f"login_success user={user_id}")


def audit_login_failure(logger: logging.Logger, user_id: str | None = None) -> None:
    suffix = f" user={user_id}" if user_id else ""
    audit_event(logger, f"login_failure{suffix}")


def audit_logout(logger: logging.Logger, user_id: str) -> None:
    audit_event(logger, f"logout user={user_id}")


def audit_authz_denied(logger: logging.Logger, user_id: str | None = None, resource: str | None = None) -> None:
    parts = ["authz_denied"]
    if user_id:
        parts.append(f"user={user_id}")
    if resource:
        parts.append(f"resource={resource}")
    audit_event(logger, " ".join(parts))


def audit_sensitive_access(logger: logging.Logger, user_id: str, resource: str) -> None:
    audit_event(logger, f"sensitive_access user={user_id} resource={resource}")


def audit_upload_decision(logger: logging.Logger, user_id: str | None, verdict: str, path: str | None = None) -> None:
    parts = [f"upload_{verdict}"]
    if user_id:
        parts.append(f"user={user_id}")
    if path:
        parts.append(f"path={path}")
    audit_event(logger, " ".join(parts))
