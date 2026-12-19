# src/auth.py
"""Authentication disabled — akses langsung ke dashboard tanpa form login."""
from __future__ import annotations
import streamlit as st


def _check_credentials(username: str, password: str) -> bool:
    return True


def verify_credentials(username: str, password: str) -> bool:
    return True


def is_authenticated() -> bool:
    st.session_state["authenticated"] = True
    st.session_state.setdefault("username", "public")
    return True


def require_login() -> bool:
    st.session_state["authenticated"] = True
    st.session_state.setdefault("username", "public")
    return True


def logout_button() -> None:
    return None


def render_logout_button() -> None:
    return None