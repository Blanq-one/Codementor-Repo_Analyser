"""The startup line that says what this server is configured to do.

The line exists to answer, from the log of a running deployment, the questions that
otherwise need the environment read against the defaults. These tests pin what it says, and -
the point of the last two - that it cannot say anything else.
"""

import logging
from dataclasses import replace

import pytest

from codeatlas.app.main import create_app
from codeatlas.app.startup_log import PREFIX, effective_settings_line, index_kinds, log_effective_settings
from codeatlas.services.llm.provider import reasoning_effort_kwargs
from codeatlas.services.qa.grounded_chat import GROUNDED, LEGACY
from codeatlas.services.retrieval.record_format import STRUCTURED, WHOLE
from codeatlas.utils.config import (
    OVERVIEW_BRIEF_OFF,
    OVERVIEW_BRIEF_ON,
    REASONING_EFFORT_MODELS,
    REASONING_EFFORTS,
    AppConfig,
)

CONFIG = AppConfig(
    embedding_provider="hash",
    embedding_model="all-MiniLM-L6-v2",
    index_dir=".codeatlas/indexes",
    state_dir=".codeatlas/state",
    llm_provider="groq",
    llm_model="openai/gpt-oss-20b",
    llm_temperature=0.2,
    api_key=None,
    auth_enabled=False,
)

# Every AppConfig attribute the line is allowed to reach for, including the two per-kind
# methods. The recorder test below fails when this list and the module disagree, in either
# direction: a field added to the line has to be added here, where the question "can this
# carry a secret?" is asked once, deliberately, by whoever adds it.
FIELDS_READ = {
    "embedding_provider",
    "record_format_for",
    "bm25_enabled_for",
    "chat_mode",
    # "off" or "on", validated at load; added deliberately with the setting it reports.
    "overview_brief",
    # "off" or "on", validated at load; added deliberately with the setting it reports.
    "citation_verifier",
    # "off" or "on", validated at load; the two narrower settings are read only while it is "on".
    "feedback_edges",
    "feedback_edge_verifier",
    "feedback_edge_retrieval",
    "llm_model",
    "llm_reasoning_effort",
    # Read by reasoning_effort_kwargs, which decides the "sent for this model" answer.
    "llm_provider",
}


class Recorder:
    """An AppConfig that answers exactly as the real one does and remembers what was asked."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self.reads: set[str] = set()

    def __getattr__(self, name: str):
        self.reads.add(name)
        return getattr(self._config, name)


# ---------- what it says ----------


def test_the_line_names_all_eight_settings() -> None:
    assert effective_settings_line(CONFIG) == (
        f"{PREFIX} embedding_provider=hash, record_format=structured, bm25=on, "
        "chat_mode=legacy, overview_brief=off, citation_verifier=off, feedback_edges=off, "
        "llm_model=openai/gpt-oss-20b, reasoning_effort=unset (sent for this model: no)"
    )


def test_the_defaults_in_the_line_are_the_defaults_in_the_config() -> None:
    """Not a restatement of the line above: these are the values docs/RESULTS.md chose."""
    assert CONFIG.record_format == STRUCTURED
    assert CONFIG.bm25_enabled is True
    assert CONFIG.chat_mode == LEGACY
    assert CONFIG.llm_reasoning_effort is None
    assert CONFIG.overview_brief == OVERVIEW_BRIEF_OFF


def test_an_overview_brief_that_is_on_says_on() -> None:
    line = effective_settings_line(replace(CONFIG, overview_brief=OVERVIEW_BRIEF_ON))
    assert "chat_mode=legacy, overview_brief=on, citation_verifier=off, feedback_edges=off, llm_model=" in line


def test_grounded_mode_and_whole_records_are_reported_as_what_they_are() -> None:
    config = replace(CONFIG, chat_mode=GROUNDED, record_format=WHOLE, bm25_enabled=False)
    line = effective_settings_line(config)
    assert "record_format=whole" in line
    assert "bm25=off" in line
    assert f"chat_mode={GROUNDED}" in line


# ---------- the two index kinds a cloudflare server runs ----------


def test_one_index_kind_for_every_provider_but_cloudflare() -> None:
    for provider in ("hash", "sentence", "fastembed"):
        assert index_kinds(replace(CONFIG, embedding_provider=provider)) == (provider,)


def test_a_cloudflare_server_names_both_of_its_indexes() -> None:
    """Under cloudflare the hash index is built too, and the two disagree by default."""
    line = effective_settings_line(replace(CONFIG, embedding_provider="cloudflare"))
    assert "embedding_provider=cloudflare" in line
    # Pinned whole and fusion-off for cloudflare, global structured and fusion-on for hash.
    assert "record_format=cloudflare:whole+hash:structured" in line
    assert "bm25=cloudflare:off+hash:on" in line


def test_agreeing_kinds_are_reported_once() -> None:
    """The kind:value form appears only when there is a disagreement to show."""
    config = replace(
        CONFIG,
        embedding_provider="cloudflare",
        record_format=WHOLE,
        cloudflare_record_format=WHOLE,
        bm25_enabled=False,
        cloudflare_bm25_enabled=False,
    )
    line = effective_settings_line(config)
    assert "record_format=whole," in line
    assert "bm25=off," in line
    assert "cloudflare:" not in line


# ---------- whether the effort is actually sent ----------


def test_an_unset_effort_says_unset_and_no() -> None:
    assert "reasoning_effort=unset (sent for this model: no)" in effective_settings_line(CONFIG)


@pytest.mark.parametrize("effort", REASONING_EFFORTS)
@pytest.mark.parametrize("model", REASONING_EFFORT_MODELS)
def test_an_effort_a_groq_model_takes_says_yes(effort: str, model: str) -> None:
    config = replace(CONFIG, llm_provider="groq", llm_model=model, llm_reasoning_effort=effort)
    assert f"reasoning_effort={effort} (sent for this model: no" not in effective_settings_line(config)
    assert f"reasoning_effort={effort} (sent for this model: yes)" in effective_settings_line(config)


@pytest.mark.parametrize(
    "provider,model",
    [
        # The right provider, a model that does not document the parameter.
        ("groq", "llama-3.1-8b-instant"),
        # The right model names, the wrong API - they mean nothing on OpenAI's own.
        ("openai", "openai/gpt-oss-20b"),
        # No provider at all: the offline fallback model never sees a request body.
        ("none", "openai/gpt-oss-20b"),
    ],
)
def test_an_effort_that_will_not_be_sent_says_so(provider: str, model: str) -> None:
    config = replace(CONFIG, llm_provider=provider, llm_model=model, llm_reasoning_effort="high")
    line = effective_settings_line(config)
    assert "reasoning_effort=high (sent for this model: no)" in line
    assert f"llm_model={model}" in line, "the model it will not be sent to is named"


@pytest.mark.parametrize("provider", ["groq", "openai", "none"])
@pytest.mark.parametrize("model", [*REASONING_EFFORT_MODELS, "llama-3.1-8b-instant", ""])
@pytest.mark.parametrize("effort", [None, *REASONING_EFFORTS])
def test_the_yes_or_no_is_the_request_body_itself(provider: str, model: str, effort: str | None) -> None:
    """The flag and the client are built from one function, so they cannot drift apart."""
    config = replace(CONFIG, llm_provider=provider, llm_model=model, llm_reasoning_effort=effort)
    sent = bool(reasoning_effort_kwargs(config))
    expected = "yes" if sent else "no"
    assert f"(sent for this model: {expected})" in effective_settings_line(config)


# ---------- nothing secret can be in it ----------

SECRET = "sk-THIS-IS-A-SECRET-VALUE"


def test_no_configured_secret_reaches_the_line(monkeypatch) -> None:
    """Every credential the server can hold, set to a sentinel, and none of them in the line.

    The API key is on AppConfig; the Cloudflare pair is deliberately not (see
    CloudflareCredentials) and is read from the environment, so both routes are covered here.
    """
    for name in ("GROQ_API_KEY", "OPENAI_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        monkeypatch.setenv(name, SECRET)
    config = replace(CONFIG, api_key=SECRET, embedding_provider="cloudflare", llm_reasoning_effort="low")
    line = effective_settings_line(config)
    assert SECRET not in line
    assert "api_key" not in line
    assert "token" not in line.lower()
    assert "account" not in line.lower()


def _reads(config: AppConfig) -> set[str]:
    recorder = Recorder(config)
    effective_settings_line(recorder)
    return recorder.reads


# Both providers, and both sides of the branch in reasoning_effort_kwargs: with the effort
# unset it returns before reading llm_provider, so one config alone does not see every field.
CONFIGS_READ_FROM = [
    CONFIG,
    replace(CONFIG, llm_reasoning_effort="high"),
    replace(CONFIG, embedding_provider="cloudflare"),
    replace(CONFIG, embedding_provider="cloudflare", llm_reasoning_effort="high"),
    # The two narrower feedback settings are read only while the master is on.
    replace(CONFIG, feedback_edges="on"),
]


@pytest.mark.parametrize("config", CONFIGS_READ_FROM)
def test_the_line_reads_only_the_fields_it_is_allowed_to(config: AppConfig) -> None:
    """The structural guarantee: a secret cannot appear because nothing reads one.

    If this fails because a setting was added to the line, add its field to FIELDS_READ -
    after checking that the field cannot hold a credential.
    """
    assert _reads(config) <= FIELDS_READ


def test_every_allowed_field_is_one_the_line_really_reads() -> None:
    """The other direction, so FIELDS_READ cannot quietly grow room for a field to hide in."""
    assert set().union(*(_reads(config) for config in CONFIGS_READ_FROM)) == FIELDS_READ


def test_the_api_key_field_is_not_one_of_them() -> None:
    assert "api_key" not in FIELDS_READ


# ---------- it is logged, once, when the app starts ----------


def test_log_effective_settings_logs_the_line_at_info(caplog) -> None:
    with caplog.at_level(logging.INFO, logger="codeatlas.app.startup_log"):
        log_effective_settings(CONFIG)
    assert [r.getMessage() for r in caplog.records] == [effective_settings_line(CONFIG)]


def test_creating_the_app_logs_it_once(caplog) -> None:
    with caplog.at_level(logging.INFO, logger="codeatlas.app.startup_log"):
        create_app(CONFIG)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(PREFIX)]
    assert lines == [effective_settings_line(CONFIG)]
