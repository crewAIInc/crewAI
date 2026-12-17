"""Behaviour shared by the Databricks LLM classes (one per gateway API)."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, ClassVar

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    model_validator,
)

from crewai.llms.base_llm import _without_placeholder
from crewai.llms.providers.databricks.auth import (
    DatabricksAuth,
    require_secure_url,
    require_workspace_host,
    workspace_id_from_url,
)
from crewai.llms.providers.databricks.gateway import (
    GATEWAY_PATHS,
    SYSTEM_AI_PREFIX,
    GatewaySurface,
    gateway_base_url,
)


logger = logging.getLogger(__name__)

_LEGACY_SERVING_PATH = "/serving-endpoints"
_legacy_base_url_hinted = False
_serving_endpoint_hinted: set[str] = set()
_estimate_logged: set[tuple[str, str]] = set()

# The gateway's answer when a model service can't be served by a native API
# (e.g. a non-Gemini model on the Gemini API); the unified API serves it.
_PASSTHROUGH_UNSUPPORTED = re.compile(r"API passthrough is not supported for model")
# (workspace host, model, native API) the gateway said it can't serve.
_native_unsupported: set[tuple[str, str, str]] = set()


def is_serving_endpoint(model: str) -> bool:
    """A Model Serving endpoint name, not a Unity Catalog model service.

    Model services are ``system.ai.<model>`` or ``<catalog>.<schema>.<service>``;
    endpoint names cannot contain dots.
    """
    return bool(model) and "." not in model


def _hint_serving_endpoint(model: str) -> None:
    if model not in _serving_endpoint_hinted:
        _serving_endpoint_hinted.add(model)
        logger.info(
            "%r is a Model Serving endpoint name, so it is called through "
            "/serving-endpoints (Chat Completions). Unity Catalog model services "
            "('system.ai.<model>' or '<catalog>.<schema>.<service>') are served "
            "by Databricks Unity Gateway.",
            model,
        )


def _is_passthrough_unsupported(error: BaseException) -> bool:
    seen: BaseException | None = error
    while seen is not None:
        if _PASSTHROUGH_UNSUPPORTED.search(str(seen)):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def _is_gateway_api_path(path: str) -> bool:
    """``path`` is (under) one of the Databricks Unity Gateway API paths."""
    return any(
        path == prefix or path.startswith(f"{prefix}/")
        for prefix in GATEWAY_PATHS.values()
    )


def _hint_legacy_base_url() -> None:
    global _legacy_base_url_hinted
    if not _legacy_base_url_hinted:
        _legacy_base_url_hinted = True
        logger.info(
            "base_url points at /serving-endpoints; Databricks LLMs call "
            "Databricks Unity Gateway, so its path on the same workspace is used."
        )


def context_window_aliases(name: str) -> list[str]:
    """Names a catalog may list a gateway model under.

    ``system.ai.gpt-5-4-mini`` -> ``gpt-5-4-mini``, ``gpt-5.4-mini``.
    """
    bare = name.removeprefix(SYSTEM_AI_PREFIX).removeprefix("databricks-")
    aliases = [bare, re.sub(r"(\d)-(\d)", r"\1.\2", bare)]
    return [
        alias for index, alias in enumerate(aliases) if alias not in aliases[:index]
    ]


class DatabricksLLMMixin(BaseModel):
    """Databricks credentials and helpers mixed into each gateway LLM class.

    ``api_key`` is taken as a Databricks personal access token. Every other
    credential source is resolved by :class:`DatabricksAuth` (SDK unified auth)
    on the first request, so building an LLM never does network I/O.

    The credentials are fixed when the LLM is built and shared by its copies;
    to use other credentials (another host, profile or token), build a new LLM.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    host: str | None = Field(
        default=None, description="Workspace URL; defaults to DATABRICKS_HOST/profile."
    )
    profile: str | None = Field(
        default=None, description="Databricks CLI profile (~/.databrickscfg)."
    )
    auth_type: str | None = Field(
        default=None, description="Force an SDK auth type, e.g. 'external-browser'."
    )
    client_id: str | None = Field(default=None, description="OAuth client ID.")
    client_secret: SecretStr | None = Field(
        default=None, exclude=True, repr=False, description="OAuth client secret."
    )
    databricks_token: SecretStr | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Personal access token (also accepted as api_key).",
    )
    databricks_config: Any = Field(
        default=None,
        exclude=True,
        repr=False,
        description="A databricks.sdk.core.Config to authenticate with.",
    )
    workspace_client: Any = Field(
        default=None,
        exclude=True,
        repr=False,
        description="A databricks.sdk.WorkspaceClient to authenticate with.",
    )
    databricks_auth: Any = Field(
        default=None,
        exclude=True,
        repr=False,
        description="A prebuilt DatabricksAuth (to share credentials between LLMs).",
    )

    # Runs before the base provider's validators (most-derived first), so a base
    # that falls back to its vendor key (GOOGLE_API_KEY, ...) never sees the PAT
    # in api_key and the PAT is never mistaken for a vendor key.
    @model_validator(mode="before")
    @classmethod
    def _take_databricks_token(cls, data: Any) -> Any:
        if isinstance(data, dict):
            token = _without_placeholder(data.pop("api_key", None))
            if token and not data.get("databricks_token"):
                data["databricks_token"] = token
            # `api_base` is accepted as an alias of `base_url`, as elsewhere in crewAI.
            api_base = data.pop("api_base", None)
            base_url = data.get("base_url")
            if api_base and not base_url:
                data["base_url"] = api_base
            elif api_base and str(api_base).rstrip("/") != str(base_url).rstrip("/"):
                logger.warning(
                    "Both base_url and api_base were given for a Databricks LLM; "
                    "using base_url and ignoring api_base."
                )
            data["provider"] = "databricks"
        return data

    @model_validator(mode="after")
    def _drop_vendor_key(self) -> Any:
        # Whatever a base filled in from its vendor environment is never used.
        self.api_key = None
        # Built now (no I/O: credentials resolve on the first request), so
        # copies of this LLM (agents, crews, kickoff_for_each) share one set of
        # credentials and one SDK token cache.
        if not isinstance(self.databricks_auth, DatabricksAuth):
            self._create_databricks_auth()
        return self

    # Databricks Unity Gateway serves no vendor Files API: files go inline.
    _inline_files_only: ClassVar[bool] = True
    # JSON output conversion goes through call(response_model=...), which this
    # provider serves, not a separately configured client.
    _structured_output_via_call: ClassVar[bool] = True
    # The context-window table (in crewai.llms.context_window) and default for
    # the API's model family.
    _context_windows: ClassVar[str] = "OPENAI_CONTEXT_WINDOWS"
    _default_context_window: ClassVar[int | None] = None
    # The unified-API LLM a native class falls back to (see _native_or_unified).
    _unified: Any = PrivateAttr(default=None)

    def file_constraints_provider(self) -> str:
        # File-type support follows the API's content-block format, not the
        # "databricks" provider name.
        return self._multimodal_formatter_name()  # type: ignore[attr-defined, no-any-return]

    # -- model name ---------------------------------------------------------------
    def _system_model_name(self) -> str | None:
        """The model a Databricks-provided service names, or ``None``.

        ``system.ai.claude-sonnet-4-5`` -> ``claude-sonnet-4-5``. A custom service
        name says nothing about the model behind it, so it gets ``None``.
        """
        model: str = self.model  # type: ignore[attr-defined]
        if not model.startswith(SYSTEM_AI_PREFIX):
            return None
        return context_window_aliases(model)[0]

    # -- auth ---------------------------------------------------------------------
    def _databricks_auth(self) -> DatabricksAuth:
        auth = self.databricks_auth
        if isinstance(auth, DatabricksAuth):
            return auth
        return self._create_databricks_auth()

    def _create_databricks_auth(self) -> DatabricksAuth:
        auth = DatabricksAuth(
            host=self.host,
            token=self.databricks_token.get_secret_value()
            if self.databricks_token
            else None,
            profile=self.profile,
            auth_type=self.auth_type,
            client_id=self.client_id,
            client_secret=(
                self.client_secret.get_secret_value() if self.client_secret else None
            ),
            config=self.databricks_config,
            workspace_client=self.workspace_client,
        )
        # Credentials now live only in the shared, copy-safe DatabricksAuth.
        self.databricks_auth = auth
        self.databricks_config = None
        self.workspace_client = None
        self.client_secret = None
        self.databricks_token = None
        return auth

    def _gateway_url(self, surface: GatewaySurface) -> str:
        explicit = getattr(self, "base_url", None)
        auth = self._databricks_auth()
        serving = is_serving_endpoint(self.model)  # type: ignore[attr-defined]
        if serving:
            _hint_serving_endpoint(self.model)  # type: ignore[attr-defined]
        if not explicit:
            host = auth.host
            return (
                f"{host}{_LEGACY_SERVING_PATH}"
                if serving
                else gateway_base_url(host, surface)
            )
        raw = require_secure_url(str(explicit).strip())
        require_workspace_host(raw, auth.host)
        url = httpx.URL(raw)
        path = url.path.rstrip("/")
        base = f"{url.scheme}://{url.netloc.decode('ascii')}"
        if serving and (
            not path or path == _LEGACY_SERVING_PATH or _is_gateway_api_path(path)
        ):
            return f"{base}{_LEGACY_SERVING_PATH}"
        if path == _LEGACY_SERVING_PATH:
            _hint_legacy_base_url()
            return gateway_base_url(base, surface)
        if not path or _is_gateway_api_path(path):
            # A bare host, or another API's gateway path (an LLM rebuilt for a
            # model on a different API keeps its base_url): this API's path.
            return gateway_base_url(base, surface)
        return f"{base}{path}"

    def _workspace_id(self) -> str | None:
        """This LLM's workspace, from its own ``base_url``'s ``?o=<id>``.

        ``None`` means the credentials' workspace (host ``?o=``, profile, or
        ``DATABRICKS_WORKSPACE_ID``) applies; the auth hook falls back to it.
        """
        return workspace_id_from_url(getattr(self, "base_url", None))

    # -- shared overrides ------------------------------------------------------
    def get_context_window_size(self) -> int:
        from crewai.llms import context_window

        default = self._default_context_window
        return context_window.resolve_context_window_size(
            self.model,  # type: ignore[attr-defined]
            getattr(context_window, self._context_windows),
            default=context_window.DEFAULT_CONTEXT_WINDOW_SIZE
            if default is None
            else default,
            extra_names=self._context_window_names(),
            configured=self.context_window_size,  # type: ignore[attr-defined]
        )

    def get_file_uploader(self) -> Any:
        """Databricks Unity Gateway serves no vendor Files API; files are sent inline."""
        return None

    def get_input_tokens_count(
        self,
        messages: str | list[Any],
        tools: list[Any] | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> int:
        """Estimate input tokens locally, about four characters per token.

        Databricks Unity Gateway serves no token-count API, so the vendor
        classes' count endpoints would cost a network round trip on every
        check and then fall back to this same estimate.
        """
        from crewai.utilities.message_utils import message_content_text

        key = (type(self).__name__, str(self.model))  # type: ignore[attr-defined]
        if key not in _estimate_logged:
            _estimate_logged.add(key)
            logger.info(
                "Token counts for %r are estimated locally (about four characters "
                "per token).",
                key[1],
            )
        if isinstance(messages, str):
            characters = len(messages)
        else:
            characters = sum(len(message_content_text(m)) for m in messages)
        return (characters + 3) // 4

    # -- native-API fallback -----------------------------------------------------
    def _native_key(self) -> tuple[str, str, str]:
        return (
            self._databricks_auth().host,
            str(self.model),  # type: ignore[attr-defined]
            str(getattr(self, "api", "")),
        )

    def _unified_llm(self) -> Any:
        """The unified-API (Responses) LLM with this LLM's settings and credentials."""
        if self._unified is None:
            from crewai.llms.providers.databricks.completion import (
                DatabricksCompletion,
            )

            settings: dict[str, Any] = {
                "model": self.model,  # type: ignore[attr-defined]
                "databricks_auth": self._databricks_auth(),
                "api": "responses",
                "max_tokens": getattr(self, "max_tokens", None)
                or getattr(self, "max_output_tokens", None),
            }
            for name in (
                "base_url",
                "temperature",
                "top_p",
                "stop",
                "stream",
                "timeout",
                "max_retries",
                "interceptor",
            ):
                value = getattr(self, name, None)
                if value is not None and name in DatabricksCompletion.model_fields:
                    settings[name] = value
            self._unified = DatabricksCompletion(
                **{k: v for k, v in settings.items() if v is not None}
            )
        return self._unified

    def _record_native_unsupported(self) -> Any:
        key = self._native_key()
        if key not in _native_unsupported:
            _native_unsupported.add(key)
            logger.warning(
                "Databricks Unity Gateway can't serve %r through the native %s API; "
                "using the unified Responses API for it instead.",
                key[1],
                getattr(self, "api", "native"),
            )
        return self._unified_llm()

    def _native_or_unified(self, *args: Any, **kwargs: Any) -> Any:
        if self._native_key() in _native_unsupported:
            return self._unified_llm().call(*args, **kwargs)
        try:
            return super().call(*args, **kwargs)  # type: ignore[misc]
        except Exception as error:
            if not _is_passthrough_unsupported(error):
                raise
            return self._record_native_unsupported().call(*args, **kwargs)

    async def _anative_or_unified(self, *args: Any, **kwargs: Any) -> Any:
        auth = self._databricks_auth()
        if not auth.is_resolved:
            # Credential resolution can block; keep it off the event loop.
            await asyncio.to_thread(lambda: auth.host)
        if self._native_key() in _native_unsupported:
            return await self._unified_llm().acall(*args, **kwargs)
        try:
            return await DatabricksLLMMixin.acall(self, *args, **kwargs)
        except Exception as error:
            if not _is_passthrough_unsupported(error):
                raise
            return await self._record_native_unsupported().acall(*args, **kwargs)

    async def acall(self, *args: Any, **kwargs: Any) -> Any:
        """Resolve credentials off the event loop, then call the provider.

        Resolving OAuth/profile credentials can take blocking network round
        trips (the Databricks SDK fetches host metadata), which must not run on
        the event loop when the async client is first built.
        """
        auth = self._databricks_auth()
        if not auth.is_resolved:
            await asyncio.to_thread(lambda: auth.host)
        return await super().acall(*args, **kwargs)  # type: ignore[misc]

    def _context_window_names(self) -> list[str]:
        return context_window_aliases(self.model)  # type: ignore[attr-defined]

    def _databricks_config_dict(self, config: dict[str, Any]) -> dict[str, Any]:
        """Serialize without secrets, so ``LLM(**config)`` rebuilds this LLM."""
        config["model"] = f"databricks/{self.model}"  # type: ignore[attr-defined]
        config.pop("custom_openai", None)
        for name in ("host", "profile", "auth_type", "client_id"):
            value = getattr(self, name)
            if value:
                config[name] = value
        if "host" not in config and isinstance(self.databricks_auth, DatabricksAuth):
            host = self.databricks_auth.resolved_host
            if host:
                config["host"] = host
        return config
