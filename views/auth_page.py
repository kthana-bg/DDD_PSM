import time

import streamlit as st

from views.ui import APP_NAME, APP_TAGLINE, button
from utils.auth_utils import (PASSWORD_RULES, complete_password_reset, login_user, register_user, request_password_reset,
                              verify_reset_token)


def _login_form():
    with st.form("login_form", clear_on_submit=False):
        email = st.text_input("Email", key="login_email", placeholder="name@example.com")
        password = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        result = login_user(email, password)
        if result["success"]:
            u = result["user"]
            st.session_state.update(logged_in=True, user=u, user_id=u["id"], username=u["username"])
            st.success(result["message"])
            time.sleep(0.5)
            st.rerun()
        else:
            st.error(result["message"])


def _register_form():
    with st.form("register_form", clear_on_submit=False):
        full_name = st.text_input("Full name", placeholder="e.g. Keerthana Bale Murali", key="reg_fullname")
        email = st.text_input("Email", key="reg_email", placeholder="name@example.com",
                              help="You sign in with this email, and we send a password reset link to it if you forget your password")
        password = st.text_input("Password", type="password", key="reg_password", help=PASSWORD_RULES)
        confirm = st.text_input("Confirm password", type="password", key="reg_confirm")
        st.caption(PASSWORD_RULES)
        submitted = st.form_submit_button("Create account", type="primary")
    if submitted:
        if password != confirm:
            st.error("The two passwords do not match.")
            return
        result = register_user(full_name, email, password)
        (st.success if result["success"] else st.error)(result["message"])


def _forgot_form():
    st.caption("Enter the email address you registered with. We will email you a link to set a new password.")
    with st.form("forgot_form", clear_on_submit=False):
        email = st.text_input("Email", key="forgot_email", placeholder="name@example.com")
        submitted = st.form_submit_button("Send reset link", type="primary")
    if submitted:
        with st.spinner("Sending email..."):
            result = request_password_reset(email)
        (st.success if result["success"] else st.error)(result["message"])


def _reset_form(token: str):
    if not verify_reset_token(token):
        st.error("This reset link is invalid or has expired. Please request a new one from the Forgot password tab.")
        if button("Back to sign in", key="reset_back"):
            st.query_params.clear()
            st.rerun()
        return
    st.subheader("Set a new password")
    with st.form("reset_form", clear_on_submit=False):
        password = st.text_input("New password", type="password", key="reset_password", help=PASSWORD_RULES)
        confirm = st.text_input("Confirm new password", type="password", key="reset_confirm")
        st.caption(PASSWORD_RULES)
        submitted = st.form_submit_button("Change password", type="primary")
    if submitted:
        result = complete_password_reset(token, password, confirm)
        if result["success"]:
            st.session_state["auth_notice"] = result["message"]
            st.query_params.clear()
            st.rerun()
        else:
            st.error(result["message"])


def render_auth_page():
    st.markdown(
        f"""<div style="text-align:center;padding:28px 0 8px 0;">
              <div class="dg-logo" style="margin:0 auto 10px auto;width:48px;height:48px;"></div>
              <h1 style="margin:4px 0 2px 0;font-size:2.4rem;background:linear-gradient(90deg,#5eead4,#7dd3fc);-webkit-background-clip:text;background-clip:text;color:transparent;">{APP_NAME}</h1>
              <p style="color:#9aa4b2;font-size:14px;margin:0;">{APP_TAGLINE}</p>
            </div>""", unsafe_allow_html=True)
    st.divider()
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        reset_token = st.query_params.get("reset")
        if reset_token:
            _reset_form(str(reset_token))
            return
        notice = st.session_state.pop("auth_notice", None)
        if notice:
            st.success(notice)
        labels = ["Sign in", "Create account", "Forgot password"]
        try:
            login_tab, register_tab, forgot_tab = st.tabs(labels, key="auth_tabs")
        except TypeError:
            login_tab, register_tab, forgot_tab = st.tabs(labels)
        with login_tab:
            _login_form()
        with register_tab:
            _register_form()
        with forgot_tab:
            _forgot_form()
        st.caption("Your trip history is stored per account on this server. No video is saved.")
