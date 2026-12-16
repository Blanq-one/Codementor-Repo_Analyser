"""CODEATLAS_FEEDBACK_EDGES and its two narrower settings are strict: two words, or no start."""

from dataclasses import replace

import pytest

from codeatlas.app.startup_log import effective_settings_line
from codeatlas.utils.config import (
    FEEDBACK_EDGES_OFF,
    FEEDBACK_EDGES_ON,
    AppConfig,
    load_config,
    validate_feedback_edges,
)

NAMES = ("CODEATLAS_FEEDBACK_EDGES", "CODEATLAS_FEEDBACK_EDGE_VERIFIER", "CODEATLAS_FEEDBACK_EDGE_RETRIEVAL")
FIELDS = ("feedback_edges", "feedback_edge_verifier", "feedback_edge_retrieval")


def test_the_defaults_are_off_for_the_master_and_on_for_the_narrower_two(monkeypatch) -> None:
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    fields = AppConfig.__dataclass_fields__
    assert [fields[f].default for f in FIELDS] == [FEEDBACK_EDGES_OFF, FEEDBACK_EDGES_ON, FEEDBACK_EDGES_ON]
    config = load_config()
    assert [getattr(config, f) for f in FIELDS] == ["off", "on", "on"]


@pytest.mark.parametrize("name,field", list(zip(NAMES, FIELDS, strict=True)))
@pytest.mark.parametrize("value,expected", [("on", "on"), (" ON ", "on"), ("Off", "off"), ("off", "off")])
def test_accepted_values(monkeypatch, name, field, value, expected) -> None:
    monkeypatch.setenv(name, value)
    assert getattr(load_config(), field) == expected


@pytest.mark.parametrize("name,field,default", [(NAMES[0], FIELDS[0], "off"), (NAMES[1], FIELDS[1], "on")])
def test_blank_is_the_default_for_that_setting(monkeypatch, name, field, default) -> None:
    for blank in ("", "   "):
        monkeypatch.setenv(name, blank)
        assert getattr(load_config(), field) == default


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("value", ["true", "1", "yes", "enabled", "onn", "false"])
def test_anything_else_stops_startup_and_names_the_variable(monkeypatch, name, value) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        load_config()


def test_the_validator_returns_the_two_words() -> None:
    assert validate_feedback_edges("on") == "on" and validate_feedback_edges(" Off ") == "off"
    with pytest.raises(ValueError):
        validate_feedback_edges("maybe")


def test_the_startup_line_reports_the_master_and_only_then_the_narrower_two() -> None:
    base = AppConfig(
        embedding_provider="hash",
        embedding_model="m",
        index_dir="i",
        state_dir="s",
        llm_provider="groq",
        llm_model="openai/gpt-oss-20b",
        llm_temperature=0.2,
        api_key=None,
        auth_enabled=False,
    )
    assert "feedback_edges=off, " in effective_settings_line(replace(base, feedback_edge_verifier="off"))
    on = effective_settings_line(replace(base, feedback_edges="on", feedback_edge_retrieval="off"))
    assert "feedback_edges=on (verifier=on, retrieval=off), " in on
