import pytest

from perseus import settings


def test_switches(monkeypatch):
    monkeypatch.delenv("X_SWITCH", raising=False)
    assert settings.switch("X_SWITCH") is None and settings.switch("X_SWITCH", "3") == "3"
    assert not settings.switch_on("X_SWITCH") and settings.switch_on("X_SWITCH", "1")
    monkeypatch.setenv("X_SWITCH", "")
    assert settings.switch("X_SWITCH", "3") == "" and not settings.switch_on("X_SWITCH", "1")
    monkeypatch.setenv("X_SWITCH", "2")
    assert settings.switch_on("X_SWITCH")


def test_a_switch_set_too_late_is_refused(monkeypatch):
    monkeypatch.setattr(settings, "_read", {})
    monkeypatch.delenv("X_SWITCH", raising=False)
    settings.switch_on("X_SWITCH", at_import=True)
    settings.check()
    monkeypatch.setenv("X_SWITCH", "0")             # the default: nothing changes
    settings.check()
    monkeypatch.setenv("X_SWITCH", "1")
    with pytest.raises(RuntimeError, match="X_SWITCH .read '0', now '1'."):
        settings.check()
