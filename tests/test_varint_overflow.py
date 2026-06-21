"""
Reproduction & verification of GHSA-vgv5-cxvh-vfxh: Integer overflow /
unbounded varint decoding in clickhouse-driver.

Vulnerability summary (before fix):
  In clickhouse_driver/varint.pyx, `read_varint` decoded LEB128 integers
  with no upper bound on:
    1. The number of loop iterations (continuation bytes keep the loop running)
    2. The `shift` variable (grows by 7 per iteration with no maximum)
    3. The decoded `result` value (no sanity check before returning)

  A malicious ClickHouse server could exploit this by sending crafted varint
  bytes in the wire protocol to:
    a) Cause an infinite loop (CPU DoS) if all bytes have the high bit set
    b) Produce an arbitrarily large decoded size value that is later used
       for memory allocation in `read_strings` (memory exhaustion)

  The inline varint decoding in bufferedreader.pyx `read_strings` had the
  same issue, with `shift` declared as `unsigned long long` (no wrapping).

Fix:
  read_varint and the inline varint loop in read_strings now enforce a
  maximum of 10 continuation bytes (the LEB128 limit for uint64). If more
  than 10 bytes are read without a termination byte, a ValueError is raised.

How to run:
    python -m pytest tests/test_varint_overflow.py -v

Expected output (after fix):
    All tests pass, demonstrating:
    - read_varint raises ValueError on all-continuation-byte input (no DoS)
    - read_varint raises ValueError on overlong varints (> 10 bytes)
    - Valid varints within the 10-byte limit still decode correctly
"""

from io import BytesIO
from unittest import TestCase

from clickhouse_driver.varint import read_varint


class MockReader:
    """Mock reader that presents a byte buffer with the read_one() interface
    expected by read_varint."""

    def __init__(self, data: bytes):
        self._stream = BytesIO(data)

    def read_one(self) -> int:
        b = self._stream.read(1)
        if not b:
            return 0x80
        return b[0]


class InfiniteReader:
    """Reader that always returns continuation bytes (high bit set),
    simulating a malicious server that never sends a termination byte."""

    def read_one(self) -> int:
        return 0x80


class TestVarintOverflowDoS(TestCase):
    """Verifies that read_varint now rejects streams that never terminate,
    preventing CPU DoS."""

    def test_infinite_loop_dos_is_fixed(self):
        """A stream of only continuation bytes (0x80) must raise ValueError
        within 10 bytes instead of looping forever."""
        reader = InfiniteReader()
        with self.assertRaises(ValueError):
            read_varint(reader)


class TestVarintOverflowLargeValue(TestCase):
    """Verifies that read_varint rejects overlong varints that would produce
    corrupted or dangerously large values."""

    def test_rejects_overlong_varint(self):
        """10 continuation bytes (0xFF) + terminator should be rejected
        because the 10th byte is still a continuation byte."""
        malicious_data = b'\xff' * 10 + b'\x7f'
        reader = MockReader(malicious_data)
        with self.assertRaises(ValueError):
            read_varint(reader)

    def test_valid_nine_byte_varint(self):
        """A 9-byte varint encoding 2^63-1 is valid LEB128 for uint64
        and should still decode correctly."""
        data = b'\xff\xff\xff\xff\xff\xff\xff\xff\x7f'
        reader = MockReader(data)
        result = read_varint(reader)
        expected = (2**63) - 1
        self.assertEqual(result, expected)

    def test_rejects_fifteen_continuation_bytes(self):
        """15 continuation bytes + terminator must be rejected as overlong."""
        malicious_data = b'\x80' * 15 + b'\x01'
        reader = MockReader(malicious_data)
        with self.assertRaises(ValueError):
            read_varint(reader)

    def test_valid_ten_byte_varint(self):
        """A 10-byte varint (9 continuation + 1 terminator) is the maximum
        valid LEB128 for uint64 and should decode correctly."""
        data = b'\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01'
        reader = MockReader(data)
        result = read_varint(reader)
        expected = (2**64) - 1
        self.assertEqual(result, expected)


class TestVarintMemoryExhaustion(TestCase):
    """Verifies that valid-length varints still work but cannot cause
    unbounded memory allocation through overlong encodings."""

    def test_valid_short_varint_still_works(self):
        """A valid 5-byte varint encoding 8 GB should still decode.
        (The actual allocation is a separate concern; the varint decoder
        only needs to reject overlong byte sequences.)"""
        target_size = 8 * 1024 * 1024 * 1024  # 8 GB

        encoded = []
        n = target_size
        while True:
            byte = n & 0x7F
            n >>= 7
            if n:
                encoded.append(byte | 0x80)
            else:
                encoded.append(byte)
                break
        malicious_varint = bytes(encoded)

        reader = MockReader(malicious_varint)
        decoded_size = read_varint(reader)

        self.assertEqual(decoded_size, target_size)
        self.assertEqual(len(malicious_varint), 5)

    def test_simple_varint_values(self):
        """Verify basic varint encoding/decoding still works."""
        for value in [0, 1, 127, 128, 255, 256, 16383, 16384]:
            encoded = []
            n = value
            while True:
                byte = n & 0x7F
                n >>= 7
                if n:
                    encoded.append(byte | 0x80)
                else:
                    encoded.append(byte)
                    break
            reader = MockReader(bytes(encoded))
            result = read_varint(reader)
            self.assertEqual(result, value)


if __name__ == '__main__':
    import unittest
    unittest.main(verbosity=2)
