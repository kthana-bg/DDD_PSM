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
        secrets = st.secrets
        value = secrets.get(name)
        if value:
            return str(value).strip()
        for _, section in secrets.items():
            if not isinstance(section, str) and hasattr(section, "get"):
                value = section.get(name)
                if value:
                    return str(value).strip()
    except Exception:
        pass
    return default


REQUIRED = ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "APP_BASE_URL")


def missing_settings() -> list:
    return [k for k in REQUIRED if not _cfg(k)]


def base_url() -> str:
    return _cfg("APP_BASE_URL").rstrip("/")


def email_configured() -> bool:
    return not missing_settings()


def send_email(to: str, subject: str, text: str, html: str = "") -> str:
    host, user = _cfg("SMTP_HOST"), _cfg("SMTP_USER")
    password = _cfg("SMTP_PASSWORD").replace(" ", "")
    sender = _cfg("SMTP_FROM", user)
    try:
        port = int(_cfg("SMTP_PORT", "587"))
    except ValueError:
        port = 587
    if not (host and user and password and to):
        return "the email settings are incomplete"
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
        return ""
    except smtplib.SMTPAuthenticationError:
        return "the mail server refused the login: check SMTP_USER and use a Gmail App Password"
    except smtplib.SMTPRecipientsRefused:
        return "the mail server refused the recipient address"
    except (smtplib.SMTPException, OSError) as exc:
        return f"could not reach the mail server ({type(exc).__name__}): check SMTP_HOST and SMTP_PORT"
