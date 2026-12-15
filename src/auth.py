"""
src/auth.py
Modul autentikasi login/logout untuk aplikasi Streamlit Kelompok 1 BDA.
Menyembunyikan sidebar sebelum login dan mencegah header Streamlit Cloud memotong kartu login.
"""
from __future__ import annotations
import hmac
import streamlit as st


def _check_credentials(username: str, password: str) -> bool:
    """Cocokkan username dan password dengan st.secrets['auth']."""
    try:
        auth_cfg = st.secrets["auth"]
    except (KeyError, FileNotFoundError):
        # Fallback khusus dev-lokal jika [auth] belum ada di secrets.toml
        return hmac.compare_digest(username, "admin") and hmac.compare_digest(password, "kelompok1-dev")

    stored = auth_cfg.get(username)
    if stored is None:
        return False
    return hmac.compare_digest(str(stored), password)


def require_login() -> None:
    """Kunci seluruh aplikasi dengan form login terpusat. Hentikan eksekusi jika belum login."""
    if st.session_state.get("authenticated"):
        return

    st.markdown(
        """
        <style>
            section[data-testid="stSidebar"],
            button[data-testid="stSidebarCollapsedControl"] {
                display: none !important;
            }
            .main .block-container,
            [data-testid="stAppViewContainer"] .block-container {
                padding-top: 4.5rem !important;
                padding-bottom: 3rem !important;
                max-width: 920px;
            }
            .login-header-card {
                background: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-top: 5px solid #0F766E;
                border-radius: 10px 10px 0 0;
                padding: 28px 32px 18px 32px;
                margin-bottom: -14px;
                text-align: center;
            }
            div[data-testid="stForm"] {
                background: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-top: none;
                border-radius: 0 0 10px 10px;
                padding: 18px 32px 26px 32px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    _, col, _ = st.columns([1, 2, 1])
    with col:
        st.markdown(
            """
            <div class="login-header-card">
                <div style="font-size:0.78rem; font-weight:600; text-transform:uppercase; letter-spacing:0.08em; color:#0F766E;">
                    Kelompok 1 · Big Data Analytics
                </div>
                <div style="font-size:1.45rem; font-weight:700; color:#0F172A; margin-top:4px; letter-spacing:-0.02em;">
                    Audit Terpadu 9 Model &amp; Unified RAG
                </div>
                <div style="font-size:0.86rem; color:#475569; margin-top:6px;">
                    Akses Terbatas &mdash; Silakan masuk untuk melanjutkan
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username", placeholder="Masukkan username (mis. dosen / reza / rafli / fahmud)")
            password = st.text_input("Password", type="password", placeholder="Masukkan password")
            submitted = st.form_submit_button("Masuk", use_container_width=True, type="primary")

        if submitted:
            if _check_credentials(username.strip(), password):
                st.session_state["authenticated"] = True
                st.session_state["username"] = username.strip()
                st.rerun()
            else:
                st.error("Username atau password salah.")

        try:
            st.secrets["auth"]
        except (KeyError, FileNotFoundError):
            st.caption("Mode dev-lokal aktif (`[auth]` belum diatur di secrets.toml). Gunakan `admin` / `kelompok1-dev`.")

    st.stop()


def logout_button() -> None:
    """Tampilkan pengguna aktif dan tombol Keluar di bagian bawah sidebar."""
    with st.sidebar:
        st.markdown("<div style='margin-top:8px;'></div>", unsafe_allow_html=True)
        username = st.session_state.get("username", "-")
        st.caption(f"Login sebagai: **{username}**")
        if st.button("Keluar", key="btn_logout_sidebar", use_container_width=True):
            st.session_state["authenticated"] = False
            st.session_state["username"] = ""
            st.rerun()