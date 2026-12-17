"""
Utilities for AES encryption and decryption (shared by modules), plus the
keyed hashes used for user lookup, passwords and session tokens.
"""

from cryptography.fernet import Fernet, InvalidToken
import base64
import hashlib
import hmac
import os


def _get_fernet(key: str) -> Fernet:
    # Derive a 32-byte base64 key from the provided string
    digest = hashlib.sha256(key.encode()).digest()
    b64key = base64.urlsafe_b64encode(digest)
    return Fernet(b64key)


def encrypt_data(data: bytes, key: str) -> bytes:
    """
    Encrypts bytes using AES (Fernet).
    """
    f = _get_fernet(key)
    return f.encrypt(data)


def decrypt_data(token: bytes, key: str) -> bytes:
    """
    Decrypts bytes using AES (Fernet).
    """
    f = _get_fernet(key)
    try:
        return f.decrypt(token)
    except InvalidToken as e:
        raise ValueError("Decryption failed: Invalid token or wrong key") from e


def encrypt_text(text: str, key: str) -> str:
    """Encrypts a string and returns the hex form that is stored in SQLite."""
    return encrypt_data(text.encode("utf-8"), key).hex()


def decrypt_text(hex_token: str, key: str) -> str:
    """Decrypts a hex string produced by encrypt_text."""
    return decrypt_data(bytes.fromhex(hex_token), key).decode("utf-8")


def lookup_key(value: str, key: str) -> str:
    """
    Keyed hash (HMAC-SHA256) of a value.

    Fernet output is different every time, so an encrypted user id cannot be
    used to find a user's rows. This hash is the same for the same user and
    cannot be reversed without the encryption key.
    """
    return hmac.new(key.encode("utf-8"), value.encode("utf-8"), hashlib.sha256).hexdigest()


# --- Passwords and session tokens --- #

_SCRYPT_N = 2 ** 14
_SCRYPT_R = 8
_SCRYPT_P = 1


def hash_password(password: str, salt_hex: str = None) -> tuple:
    """Returns (salt_hex, hash_hex) for a password using scrypt."""
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=32
    )
    return salt.hex(), digest.hex()


def verify_password(password: str, salt_hex: str, hash_hex: str) -> bool:
    """Checks a password against a stored scrypt hash."""
    _, candidate = hash_password(password, salt_hex)
    return hmac.compare_digest(candidate, hash_hex)


def hash_token(token: str) -> str:
    """Session tokens are stored as SHA-256 hashes, never as the token itself."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
