# src/auth.py
"""Authentication disabled — direct public access mode (kompatibel v1 & v2)."""
from __future__ import annotations
import streamlit as st


def _check_credentials(username: str, password: str) -> bool:
    """Always return True while authentication is disabled."""
    return True


def verify_credentials(username: str, password: str) -> bool:
    """Always return True while authentication is disabled."""
    return True


def is_authenticated() -> bool:
    """Always return True in public access mode."""
    st.session_state["authenticated"] = True
    st.session_state.setdefault("username", "public")
    return True


def require_login() -> bool:
    """Bypass login gate so the app opens directly without login."""
    st.session_state["authenticated"] = True
    st.session_state.setdefault("username", "public")
    return True


def login_gate() -> bool:
    """Alias for require_login()."""
    return require_login()


def check_auth() -> bool:
    """Alias for require_login()."""
    return require_login()


def logout_button() -> None:
    """Disabled: no logout button rendered in sidebar."""
    return None


def render_logout_button() -> None:
    """Disabled: no logout button rendered in sidebar."""
    return None