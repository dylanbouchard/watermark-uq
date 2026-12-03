"""Keyed hashing: the source of every watermark's pseudo-randomness.

It works in two steps:
  1. window_seed(key, last h tokens)   -> one 32-bit seed per sequence
  2. token_hash(seed, candidate ids)   -> one 32-bit number per candidate token

The detector repeats both steps with the same key, which is how it recognises the watermark.
Values live in int64 tensors but always stay below 2**32, so results are the same on CPU, CUDA
and MPS.
"""
import torch

MASK32 = 0xFFFFFFFF


def _mul32(x, c):
    """(x * c) mod 2**32 without overflowing int64: multiply by the two 16-bit halves of c."""
    return (x * (c & 0xFFFF) + (((x * (c >> 16)) & 0xFFFF) << 16)) & MASK32


def mix32(x):
    """lowbias32 (Chris Wellons): a well-mixed 32-bit integer hash."""
    x = x & MASK32
    x = x ^ (x >> 16)
    x = _mul32(x, 0x7FEB352D)
    x = x ^ (x >> 15)
    x = _mul32(x, 0x846CA68B)
    return x ^ (x >> 16)


def fold(h, x):
    """Mix a new value x into the running hash h."""
    return mix32(h ^ mix32(torch.as_tensor(x, device=h.device) + 0x9E3779B9))


def window_seed(key, window):
    """One seed per row (B,) from the key and the context window of token ids (B, h).
    `key` is an integer tensor: a single key, or (B,) with one key per row."""
    h = mix32(key)
    for j in range(window.shape[1]):
        h = fold(h, window[:, j])
    return h


def token_hash(seeds, token_ids, salt=0):
    """32-bit hash (B, k) of each candidate token (B, k) under its row's seed (B,).
    Each salt gives a separate hash; SynthID uses one per tournament layer."""
    if salt:
        seeds = fold(seeds, salt)
    return fold(seeds.unsqueeze(-1), token_ids)


def to_uniform(x):
    """Map 32-bit hashes to floats strictly inside (0, 1). Only the top 23 bits are used: with
    more, float32 would round the largest values up to exactly 1."""
    return ((x >> 9).float() + 0.5) / 2**23
