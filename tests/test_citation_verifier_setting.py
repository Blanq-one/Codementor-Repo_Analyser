"""CODEATLAS_CITATION_VERIFIER and the `agents` chat mode are strict settings: two words, or no start."""

import pytest

from codeatlas.services.qa.grounded_chat import (
    AGENTS,
    CHAT_MODES,
    LEGACY,
    unknown_chat_mode_message,
    validate_chat_mode,
)
from codeatlas.utils.config import (
    CITATION_VERIFIER_OFF,
    CITATION_VERIFIER_ON,
    AppConfig,
    load_config,
    validate_citation_verifier,
)


def test_the_default_is_off_on_the_field_and_in_the_loader(monkeypatch) -> None:
    monkeypatch.delenv("CODEATLAS_CITATION_VERIFIER", raising=False)
    assert AppConfig.__dataclass_fields__["citation_verifier"].default == CITATION_VERIFIER_OFF
    assert load_config().citation_verifier == CITATION_VERIFIER_OFF


@pytest.mark.parametrize("value,expected", [("", "off"), ("  ", "off"), ("on", "on"), (" ON ", "on"), ("Off", "off")])
def test_accepted_values(monkeypatch, value, expected) -> None:
    monkeypatch.setenv("CODEATLAS_CITATION_VERIFIER", value)
    assert load_config().citation_verifier == expected


@pytest.mark.parametrize("value", ["true", "1", "yes", "enabled", "onn"])
def test_anything_else_stops_startup_and_names_the_variable(monkeypatch, value) -> None:
    monkeypatch.setenv("CODEATLAS_CITATION_VERIFIER", value)
    with pytest.raises(ValueError, match="CODEATLAS_CITATION_VERIFIER"):
        load_config()


def test_the_validator_returns_the_two_words() -> None:
    assert validate_citation_verifier(CITATION_VERIFIER_ON) == "on"
    assert validate_citation_verifier("off") == "off"


def test_agents_is_a_chat_mode_and_legacy_is_still_the_default(monkeypatch) -> None:
    assert AGENTS in CHAT_MODES and validate_chat_mode(" Agents ") == "agents"
    monkeypatch.delenv("CODEATLAS_CHAT_MODE", raising=False)
    assert load_config().chat_mode == LEGACY
    assert "agents" in unknown_chat_mode_message("nope")
    with pytest.raises(ValueError):
        validate_chat_mode("agent")
