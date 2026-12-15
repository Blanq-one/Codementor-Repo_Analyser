"""CODEATLAS_AUTH_ENABLED and CODEATLAS_INDEX_CACHE accept exactly true or false.

They used to compare against "true", so a typo such as "ture" quietly read as false and, for
authentication, turned the admin endpoints open. Now anything else stops the app at startup.
"""

import pytest

from codeatlas.utils.config import load_config

SETTINGS = {
    "CODEATLAS_AUTH_ENABLED": "auth_enabled",
    "CODEATLAS_INDEX_CACHE": "index_cache_enabled",
}


@pytest.fixture(autouse=True)
def _nothing_set(monkeypatch):
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("name,field", SETTINGS.items())
def test_unset_keeps_the_default_of_true(name, field) -> None:
    assert getattr(load_config(), field) is True


@pytest.mark.parametrize("name,field", SETTINGS.items())
@pytest.mark.parametrize(
    "value,expected",
    [
        ("true", True),
        ("false", False),
        ("TRUE", True),
        ("False", False),
        ("  true  ", True),
        (" FALSE ", False),
        ("", True),
        ("   ", True),
    ],
)
def test_accepted_values(monkeypatch, name, field, value, expected) -> None:
    monkeypatch.setenv(name, value)
    assert getattr(load_config(), field) is expected


@pytest.mark.parametrize("name", SETTINGS)
@pytest.mark.parametrize("value", ["ture", "flase", "1", "0", "yes", "no", "on", "off", "enabled"])
def test_anything_else_stops_startup_and_names_the_variable(monkeypatch, name, value) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError) as error:
        load_config()
    assert name in str(error.value)
    assert "true or false" in str(error.value)
