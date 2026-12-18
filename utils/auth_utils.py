import hashlib
import hmac
import html as htmllib
import os
import re
import secrets
from datetime import datetime, timedelta, timezone

from database.db_manager import (create_reset_token, create_user, delete_reset_tokens, get_latest_reset_time,
                                 get_reset_token, get_user_by_email, get_user_by_username, update_password)
from utils.email_utils import base_url, email_configured, missing_settings, send_email

PBKDF2_ITERATIONS = 200_000
MIN_PASSWORD_LENGTH = 8
RESET_TTL_MINUTES = 10
RESET_COOLDOWN_SECONDS = 60
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PASSWORD_RULES = "At least 8 characters, with an uppercase letter, a number and a symbol (for example ! @ # $ %)."


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _stamp(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def password_problems(password: str) -> list:
    password = password or ""
    problems = []
    if len(password) < MIN_PASSWORD_LENGTH:
        problems.append(f"at least {MIN_PASSWORD_LENGTH} characters")
    if not re.search(r"[A-Z]", password):
        problems.append("an uppercase letter")
    if not re.search(r"[0-9]", password):
        problems.append("a number")
    if not re.search(r"[^A-Za-z0-9]", password):
        problems.append("a symbol")
    return problems


def password_error(password: str) -> str:
    problems = password_problems(password)
    if not problems:
        return ""
    return "Password must contain " + ", ".join(problems[:-1]) + (" and " if len(problems) > 1 else "") + problems[-1] + "."


def hash_password(password: str, salt: bytes = None) -> str:
    salt = salt or os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iters, salt_hex, hash_hex = stored.split("$")
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters))
        return hmac.compare_digest(dk.hex(), hash_hex)
    except Exception:
        return False


def register_user(full_name: str, email: str, password: str) -> dict:
    full_name = (full_name or "").strip()
    email = (email or "").strip().lower()
    if not full_name:
        return {"success": False, "message": "Please enter your full name."}
    if not EMAIL_PATTERN.fullmatch(email) or len(email) > 254:
        return {"success": False, "message": "Please enter a valid email address."}
    error = password_error(password)
    if error:
        return {"success": False, "message": error}
    if get_user_by_email(email) or get_user_by_username(email):
        return {"success": False, "message": "That email address is already registered."}
    uid = create_user(email, hash_password(password), full_name, email)
    if uid == -1:
        return {"success": False, "message": "Could not create the account. Please try again."}
    return {"success": True, "message": "Account created successfully. Select Sign in above to log in.", "user_id": uid}


def request_password_reset(email: str) -> dict:
    email = (email or "").strip().lower()
    if not EMAIL_PATTERN.fullmatch(email):
        return {"success": False, "message": "Please enter a valid email address."}
    if not email_configured():
        return {"success": False, "message": "Email sending is not set up on this server. Missing settings: " + ", ".join(missing_settings()) + "."}
    user = get_user_by_email(email)
    if not user:
        return {"success": False, "message": "No account is registered with that email address. Please check the spelling or create an account."}
    last = get_latest_reset_time(user["id"])
    if last:
        try:
            if (_utc_now() - datetime.fromisoformat(last)).total_seconds() < RESET_COOLDOWN_SECONDS:
                return {"success": True, "message": f"A reset link was sent to {email} a moment ago. Please check your inbox and spam folder, or wait a minute and try again."}
        except ValueError:
            pass
    token = secrets.token_urlsafe(32)
    create_reset_token(user["id"], _token_hash(token), _stamp(_utc_now() + timedelta(minutes=RESET_TTL_MINUTES)))
    link = f"{base_url()}/?reset={token}"
    name = user.get("full_name") or user["username"]
    text = (f"Hello {name},\n\nWe received a request to reset your VisionMate password.\n\n"
            f"To set a new password, open this link within {RESET_TTL_MINUTES} minutes:\n{link}\n\n"
            "If you did not ask for this, you can ignore this email and your password will stay the same.\n")
    safe = htmllib.escape(name)
    html = (f"<p>Hello {safe},</p><p>We received a request to reset your VisionMate password.</p>"
            f"<p><a href=\"{link}\">Set a new password</a> (the link works for {RESET_TTL_MINUTES} minutes).</p>"
            "<p>If you did not ask for this, you can ignore this email and your password will stay the same.</p>")
    error = send_email(email, "VisionMate: reset your password", text, html)
    if error:
        return {"success": False, "message": f"The email could not be sent: {error}."}
    return {"success": True, "message": f"We have sent a password reset link to {email}. Please check your inbox and spam folder. The link works for {RESET_TTL_MINUTES} minutes."}


def verify_reset_token(token: str):
    if not token:
        return None
    row = get_reset_token(_token_hash(token))
    if not row or row["expires_at"] <= _stamp(_utc_now()):
        return None
    return row


def complete_password_reset(token: str, password: str, confirm: str) -> dict:
    row = verify_reset_token(token)
    if not row:
        return {"success": False, "expired": True, "message": "This reset link is invalid or has expired. Please request a new one."}
    error = password_error(password)
    if error:
        return {"success": False, "message": error}
    if password != confirm:
        return {"success": False, "message": "The two passwords do not match."}
    update_password(row["user_id"], hash_password(password))
    delete_reset_tokens(row["user_id"])
    return {"success": True, "message": "Your password has been changed. You can now sign in."}


def login_user(email: str, password: str) -> dict:
    ident = (email or "").strip().lower()
    user = get_user_by_email(ident) or get_user_by_username(ident)
    if not user or not verify_password(password or "", user["password_hash"]):
        return {"success": False, "message": "Wrong email or password."}
    user = {k: v for k, v in user.items() if k != "password_hash"}
    return {"success": True, "message": f"Welcome back, {user.get('full_name') or user['username']}.", "user": user}
