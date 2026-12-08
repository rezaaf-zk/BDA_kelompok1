# src/auth.py
"""Authentication helpers — login form, session state, logout."""
from __future__ import annotations
import hmac
import streamlit as st


def _check_credentials(username: str, password: str) -> bool:
    """Return True if username/password match secrets."""
    try:
        auth_cfg = st.secrets["auth"]
    except (KeyError, FileNotFoundError):
        # Dev-local fallback: only when [auth] section is entirely absent
        return hmac.compare_digest(username, "admin") and hmac.compare_digest(password, "kelompok1-dev")

    stored = auth_cfg.get(username)
    if stored is None:
        return False
    return hmac.compare_digest(str(stored), password)


def require_login() -> None:
    """Gate the app behind a login form. Halts execution if not authenticated."""
    if st.session_state.get("authenticated"):
        return

    # Centered container
    _, col, _ = st.columns([1, 2, 1])
    with col:
        st.markdown("""
<div style="
    background:#FFFFFF;
    border:1px solid #CBD5E1;
    border-radius:10px;
    padding:36px 40px;
    margin-top:40px;
">
  <div style="text-align:center; margin-bottom:24px;">
    <div style="font-size:1.5rem; font-weight:700; color:#1E3A5F; letter-spacing:-0.02em;">
      Kelompok 1 Analytics Portal
    </div>
    <div style="font-size:0.85rem; color:#475569; margin-top:4px;">
      Akses Terbatas &mdash; Autentikasi Diperlukan
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username", placeholder="Masukkan username")
            password = st.text_input("Password", type="password", placeholder="Masukkan password")
            submitted = st.form_submit_button("Masuk", use_container_width=True, type="primary")

        if submitted:
            if _check_credentials(username.strip(), password):
                st.session_state["authenticated"] = True
                st.session_state["username"] = username.strip()
                st.rerun()
            else:
                st.error("Username atau password salah.", icon=None)

        # Dev-local hint — only shown when [auth] section missing from secrets
        try:
            st.secrets["auth"]
        except (KeyError, FileNotFoundError):
            st.caption(
                "Mode dev-lokal aktif (secrets.toml tidak ditemukan). "
                "Gunakan admin / kelompok1-dev untuk login."
            )

    st.stop()


def logout_button() -> None:
    """Render a logout button in the sidebar. Call after require_login()."""
    with st.sidebar:
        st.markdown("<div style='margin-top:8px;'></div>", unsafe_allow_html=True)
        username = st.session_state.get("username", "")
        st.caption(f"Login sebagai: **{username}**")
        if st.button("Keluar", use_container_width=True):
            st.session_state["authenticated"] = False
            st.session_state["username"] = ""
            st.rerun()
