"""
DB TLS validation helper (no network calls).
"""

import os
import ipaddress


def validate_db_tls_config(env: dict | None = None) -> dict:
    env = env or os.environ
    require_tls = env.get("DB_REQUIRE_TLS", "0").lower() in {"1", "true", "yes"}
    ssl_mode = env.get("DB_SSL_MODE", "")
    ca_path = env.get("DB_ROOT_CA_PATH", "")
    encrypt = (env.get("MSSQL_ENCRYPT") or "yes").strip().lower()
    trust_cert = (env.get("MSSQL_TRUST_SERVER_CERTIFICATE") or "no").strip().lower()
    host = (env.get("MSSQL_HOST") or "").strip()
    hostname_in_cert = (env.get("MSSQL_HOSTNAME_IN_CERTIFICATE") or "").strip()
    findings = []
    if not require_tls:
        findings.append("DB_REQUIRE_TLS not enabled")
    if not ssl_mode or ssl_mode.lower() not in {"verify-full", "require", "verify-ca"}:
        findings.append("DB_SSL_MODE not enforcing certificate validation")
    if not ca_path:
        findings.append("DB_ROOT_CA_PATH missing")
    if encrypt not in {"yes", "true"}:
        findings.append("MSSQL_ENCRYPT not enforcing TLS")
    if trust_cert in {"yes", "true", "1"}:
        findings.append("MSSQL_TRUST_SERVER_CERTIFICATE should be disabled")
    try:
        if host:
            ipaddress.ip_address(host)
            if not hostname_in_cert:
                findings.append("MSSQL_HOSTNAME_IN_CERTIFICATE required when MSSQL_HOST is an IP")
    except ValueError:
        # Host is not an IP literal; nothing to enforce here
        pass
    status = "pass" if not findings else "fail"
    return {"status": status, "findings": findings}
