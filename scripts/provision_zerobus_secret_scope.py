"""Provision Databricks Secret Scope and Service Principal OAuth credentials for Zerobus Ingest."""

from __future__ import annotations

import dataclasses
import os
from typing import Any

import click
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import ResourceAlreadyExists
from databricks.sdk.service.workspace import AclPermission

DEFAULT_CLIENT_ID_KEY: str = "client_id"
DEFAULT_CLIENT_SECRET_KEY: str = "client_secret"
DEFAULT_SECRET_LIFETIME_SECONDS: int = 30 * 24 * 3600


@dataclasses.dataclass(frozen=True)
class ZerobusSecretScopeConfig:
    """Target secret scope, Service Principal UUID, and OAuth minting options for Zerobus Ingest."""

    scope_name: str
    service_principal_id: str
    mint_new_secret: bool = False
    lifetime_seconds: int = DEFAULT_SECRET_LIFETIME_SECONDS
    client_id_key: str = DEFAULT_CLIENT_ID_KEY
    client_secret_key: str = DEFAULT_CLIENT_SECRET_KEY


def _ensure_secret_scope(client: WorkspaceClient, scope_name: str) -> None:
    """Create a Databricks-backed secret scope idempotently."""
    try:
        client.secrets.create_scope(scope=scope_name)
        click.echo(f"Created Databricks secret scope '{scope_name}'.")
    except ResourceAlreadyExists:
        click.echo(f"Databricks secret scope '{scope_name}' already exists.")


def _find_service_principal_numeric_id(client: WorkspaceClient, application_id: str) -> str:
    """Resolve the numeric Databricks Service Principal ID matching an OAuth application UUID."""
    for sp in client.service_principals.list(filter=f"applicationId eq '{application_id}'"):
        if sp.application_id == application_id and sp.id is not None:
            return str(sp.id)
    raise click.ClickException(f"Service Principal with application_id='{application_id}' not found in workspace.")


def _resolve_oauth_secret(client: WorkspaceClient, config: ZerobusSecretScopeConfig) -> str:
    """Resolve SP OAuth client secret strictly from env var or in-memory Databricks SDK minting."""
    if not config.mint_new_secret:
        raw_secret = os.environ.get("ZEROBUS_CLIENT_SECRET") or os.environ.get("DATABRICKS_CLIENT_SECRET") or ""
        env_secret = raw_secret.strip()
        if not env_secret:
            raise click.ClickException(
                "Provide ZEROBUS_CLIENT_SECRET (or DATABRICKS_CLIENT_SECRET) in environment, "
                "or pass --mint-new-secret to mint an OAuth M2M secret in-memory via Databricks SDK."
            )
        return env_secret

    sp_numeric_id = _find_service_principal_numeric_id(client, config.service_principal_id)
    created: Any = client.service_principal_secrets_proxy.create(
        service_principal_id=sp_numeric_id,
        lifetime=f"{max(3600, config.lifetime_seconds)}s",
    )
    if not getattr(created, "secret", None):
        raise click.ClickException("Databricks SDK returned an empty OAuth secret response.")
    click.echo(
        f"Minted fresh OAuth M2M secret in-memory for SP '{config.service_principal_id}' "
        f"(secret_id={getattr(created, 'id', '<unknown>')}, expire_time={getattr(created, 'expire_time', '<unset>')})."
    )
    return str(created.secret)


def provision_zerobus_secret_scope(
    client: WorkspaceClient,
    config: ZerobusSecretScopeConfig,
) -> None:
    """Idempotently provision secret scope, store SP OAuth credentials, and grant READ ACL (zero secret echo)."""
    _ensure_secret_scope(client, config.scope_name)
    oauth_secret = _resolve_oauth_secret(client, config)
    client.secrets.put_secret(
        scope=config.scope_name,
        key=config.client_id_key,
        string_value=config.service_principal_id,
    )
    client.secrets.put_secret(
        scope=config.scope_name,
        key=config.client_secret_key,
        string_value=oauth_secret,
    )
    client.secrets.put_acl(
        scope=config.scope_name,
        principal=config.service_principal_id,
        permission=AclPermission.READ,
    )
    click.echo(
        f"Stored '{config.client_id_key}' and '{config.client_secret_key}' in scope '{config.scope_name}' "
        f"and granted READ ACL to Service Principal '{config.service_principal_id}'."
    )


@click.command()
@click.option("--profile", default=None, type=str, help="Databricks CLI profile (omit to use DATABRICKS_* env vars).")
@click.option("--scope", required=True, type=str, help="Target secret scope name (e.g. recommender-zerobus-dev).")
@click.option(
    "--service-principal-id",
    required=True,
    type=str,
    help="Databricks Service Principal Application UUID granted Zerobus MODIFY and secret READ ACL.",
)
@click.option(
    "--mint-new-secret",
    is_flag=True,
    default=False,
    help="Mint a new OAuth M2M secret in-memory via Databricks SDK instead of reading ZEROBUS_CLIENT_SECRET.",
)
@click.option(
    "--lifetime-seconds",
    default=DEFAULT_SECRET_LIFETIME_SECONDS,
    type=int,
    show_default=True,
    help="OAuth secret lifetime in seconds when --mint-new-secret is set.",
)
def main(
    profile: str | None,
    scope: str,
    service_principal_id: str,
    mint_new_secret: bool,
    lifetime_seconds: int,
) -> None:
    """Provision Databricks Secret Scope and READ ACL for Zerobus Ingest Service Principal."""
    client = WorkspaceClient(profile=profile) if profile else WorkspaceClient()
    provision_zerobus_secret_scope(
        client,
        ZerobusSecretScopeConfig(
            scope_name=scope,
            service_principal_id=service_principal_id,
            mint_new_secret=mint_new_secret,
            lifetime_seconds=lifetime_seconds,
        ),
    )


if __name__ == "__main__":
    main()
