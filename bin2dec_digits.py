
# bin2dec_digits.py
# Lossless conversion between bytes and a decimal-only digit string (0–9),
# using big-integer radix conversion with a fixed-width decimal length prefix.

from typing import List

def encode_bytes_to_digits(data: bytes, length_prefix_digits: int = 12) -> str:
    nbytes = len(data)
    header = f"{nbytes:0{length_prefix_digits}d}"
    # Convert data bytes (big-endian) into a big integer
    N = int.from_bytes(data, "big", signed=False) if nbytes > 0 else 0
    # Decimal representation (no leading zeros unless N==0)
    body = "0" if N == 0 else str(N)
    return header + body

def decode_digits_to_bytes(digits_str: str, length_prefix_digits: int = 12) -> bytes:
    if len(digits_str) < length_prefix_digits:
        raise ValueError("Not enough digits for length prefix")
    nbytes = int(digits_str[:length_prefix_digits])
    body = digits_str[length_prefix_digits:].lstrip()  # just in case
    body = body if body != "" else "0"
    N = int(body, 10)
    # Convert back to bytes with the exact original length
    return N.to_bytes(nbytes, "big", signed=False) if nbytes > 0 else b""

def encode_text_to_digits(text: str, length_prefix_digits: int = 12) -> str:
    return encode_bytes_to_digits(text.encode("utf-8"), length_prefix_digits)

def decode_digits_to_text(digits_str: str, length_prefix_digits: int = 12) -> str:
    data = decode_digits_to_bytes(digits_str, length_prefix_digits)
    return data.decode("utf-8")
