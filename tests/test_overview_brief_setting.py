"""CODEATLAS_OVERVIEW_BRIEF: "off" or "on", default off, anything else stops the app starting."""

import pytest

from codeatlas.utils.config import (
    OVERVIEW_BRIEF_MODES,
    OVERVIEW_BRIEF_OFF,
    OVERVIEW_BRIEF_ON,
    AppConfig,
    load_config,
    validate_overview_brief,
)

NAME = "CODEATLAS_OVERVIEW_BRIEF"


def test_the_two_values_and_the_default():
    assert OVERVIEW_BRIEF_MODES == ("off", "on")
    assert AppConfig.__dataclass_fields__["overview_brief"].default == OVERVIEW_BRIEF_OFF


def test_unset_is_off(monkeypatch):
    monkeypatch.delenv(NAME, raising=False)
    assert load_config().overview_brief == OVERVIEW_BRIEF_OFF


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_is_off(monkeypatch, blank):
    monkeypatch.setenv(NAME, blank)
    assert load_config().overview_brief == OVERVIEW_BRIEF_OFF


@pytest.mark.parametrize(("raw", "expected"), [("off", "off"), ("on", "on"), (" ON ", "on"), ("Off", "off")])
def test_off_and_on_in_any_case(monkeypatch, raw, expected):
    monkeypatch.setenv(NAME, raw)
    assert load_config().overview_brief == expected


@pytest.mark.parametrize("raw", ["true", "false", "1", "0", "yes", "no", "enabled", "of", "onn"])
def test_anything_else_is_rejected_at_startup(monkeypatch, raw):
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(ValueError) as exc:
        load_config()
    message = str(exc.value)
    assert repr(raw) in message
    assert NAME in message
    assert "off" in message and "on" in message


def test_the_validator_is_the_same_rule():
    assert validate_overview_brief(OVERVIEW_BRIEF_ON) == "on"
    with pytest.raises(ValueError):
        validate_overview_brief("true")


def test_it_is_documented_as_off_in_env_example():
    from pathlib import Path

    lines = (Path(__file__).resolve().parent.parent / ".env.example").read_text("utf-8").splitlines()
    assert f"{NAME}=off" in lines
