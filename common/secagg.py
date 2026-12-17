"""
Secure aggregation by pairwise masking.

This is a simplified form of the protocol in Bonawitz et al., "Practical
Secure Aggregation for Privacy-Preserving Machine Learning" (2017).

How it works:
- Every client has an X25519 key pair. The server passes the public keys around.
- Each pair of clients derives the same secret key (Diffie-Hellman + HKDF),
  and from it the same stream of random numbers (ChaCha20), the "mask".
- A client turns its weight update into whole numbers, multiplies by its
  number of training examples, then adds the mask for every partner with a
  larger public key and subtracts it for every partner with a smaller one.
- All arithmetic is modulo 2^32. When the server adds the masked updates of
  all clients, every mask is added once and subtracted once, so it cancels.
  The server is left with the sum of the updates and never sees a single one.

What this simplified version does not do:
- It has no recovery if a client drops out in the middle of a round. The
  round is skipped instead (the full protocol uses secret sharing for this).
- The server relays the public keys and is assumed to follow the protocol
  ("honest but curious"). Keys are not signed.
- With only two clients, each client can work out the other's update from the
  new global model. Use three or more.
"""

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

PUBLIC_KEY_BYTES = 32
# An update value in [-clip, +clip] becomes a whole number in [0, QUANT_LEVELS].
# The number of levels is even so that an update of exactly 0 stays 0.
QUANT_LEVELS = 2 ** 16 - 2
# Largest number of examples one client can report as its weight.
MAX_WEIGHT = 4095
MODULUS = 2 ** 32


def generate_keypair():
    """Returns (private_key, public_key_bytes)."""
    private_key = X25519PrivateKey.generate()
    public_bytes = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
    )
    return private_key, public_bytes


def join_public_keys(public_keys) -> bytes:
    """Packs public keys into one byte string, in sorted order."""
    return b"".join(sorted(public_keys))


def split_public_keys(blob: bytes) -> list:
    """Reverses join_public_keys."""
    if len(blob) % PUBLIC_KEY_BYTES != 0:
        raise ValueError("Public key list has the wrong length")
    return [blob[i:i + PUBLIC_KEY_BYTES] for i in range(0, len(blob), PUBLIC_KEY_BYTES)]


def _pair_key(private_key, peer_public: bytes, server_round: int) -> bytes:
    """The 32-byte key two clients share for one round."""
    shared = private_key.exchange(X25519PublicKey.from_public_bytes(peer_public))
    return HKDF(
        algorithm=hashes.SHA256(), length=32, salt=None,
        info=b"fedsolace-secagg|round=%d" % server_round,
    ).derive(shared)


def _mask_stream(pair_key: bytes):
    """A ChaCha20 keystream. The key is used for one pair and one round only."""
    return Cipher(algorithms.ChaCha20(pair_key, b"\x00" * 16), mode=None).encryptor()


def _next_mask(stream, shape) -> np.ndarray:
    size = int(np.prod(shape)) if len(shape) else 1
    raw = stream.update(bytes(4 * size))
    return np.frombuffer(raw, dtype="<u4").reshape(shape)


def quantize(update: np.ndarray, clip: float) -> np.ndarray:
    """Maps values in [-clip, clip] to whole numbers in [0, QUANT_LEVELS]."""
    clipped = np.clip(np.asarray(update, dtype=np.float64), -clip, clip)
    return np.asarray(np.rint((clipped + clip) / (2 * clip) * QUANT_LEVELS), dtype=np.uint32)


def clipped_fraction(updates, clip: float) -> float:
    """Share of update values that were outside [-clip, clip]."""
    total = sum(u.size for u in updates)
    outside = sum(int(np.count_nonzero(np.abs(u) > clip)) for u in updates)
    return outside / total if total else 0.0


def mask_update(updates, weight: int, clip: float, private_key, my_public: bytes,
                peer_publics, server_round: int) -> list:
    """
    Quantizes, weights and masks a client's update.

    updates: list of float arrays (new weights minus the global weights).
    weight: number of training examples, at most MAX_WEIGHT.
    peer_publics: public keys of all clients in the round (may include my own).
    """
    if not 1 <= weight <= MAX_WEIGHT:
        raise ValueError(f"weight must be between 1 and {MAX_WEIGHT}")
    # np.asarray keeps single numbers (0-dimensional arrays) as arrays
    masked = [np.asarray(quantize(u, clip) * np.uint32(weight), dtype=np.uint32) for u in updates]
    for peer in peer_publics:
        if peer == my_public:
            continue
        stream = _mask_stream(_pair_key(private_key, peer, server_round))
        add = my_public < peer
        for arr in masked:
            mask = _next_mask(stream, arr.shape)
            if add:
                np.add(arr, mask, out=arr)       # uint32 wraps around: modulo 2^32
            else:
                np.subtract(arr, mask, out=arr)
    return masked


def unmask_mean(masked_updates, weights, clip: float) -> list:
    """
    Adds the masked updates of all clients and returns the weighted mean update.

    masked_updates: one list of uint32 arrays per client.
    weights: the weight each client used, in the same order.
    """
    total_weight = int(sum(weights))
    if total_weight < 1:
        raise ValueError("Total weight must be positive")
    if total_weight * QUANT_LEVELS >= MODULUS:
        raise ValueError("Too many examples in one round for 32-bit secure aggregation")
    mean_updates = []
    for layer in zip(*masked_updates):
        total = np.zeros(layer[0].shape, dtype=np.uint32)
        for arr in layer:
            np.add(total, np.asarray(arr, dtype=np.uint32), out=total)
        mean_q = total.astype(np.float64) / total_weight
        mean_updates.append((mean_q / QUANT_LEVELS * 2 * clip - clip).astype(np.float32))
    return mean_updates
