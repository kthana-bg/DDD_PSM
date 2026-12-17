import os
import smtplib
import ssl
from email.message import EmailMessage

import streamlit as st


def _cfg(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value:
        return value.strip()
    try:
        value = st.secrets.get(name)
        if value:
            return str(value).strip()
    except Exception:
        pass
    return default


def base_url() -> str:
    return _cfg("APP_BASE_URL").rstrip("/")


def email_configured() -> bool:
    return all(_cfg(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "APP_BASE_URL"))


def send_email(to: str, subject: str, text: str, html: str = "") -> bool:
    host, user, password = _cfg("SMTP_HOST"), _cfg("SMTP_USER"), _cfg("SMTP_PASSWORD")
    sender = _cfg("SMTP_FROM", user)
    try:
        port = int(_cfg("SMTP_PORT", "587"))
    except ValueError:
        port = 587
    if not (host and user and password and to):
        return False
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to
    msg.set_content(text)
    if html:
        msg.add_alternative(html, subtype="html")
    try:
        context = ssl.create_default_context()
        if port == 465:
            with smtplib.SMTP_SSL(host, port, context=context, timeout=20) as server:
                server.login(user, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=20) as server:
                server.starttls(context=context)
                server.login(user, password)
                server.send_message(msg)
        return True
    except Exception:
        return False
