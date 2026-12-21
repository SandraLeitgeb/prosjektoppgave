"""Read ASCII or Prusa binary G-code without re-slicing geometry.

Format reference: https://github.com/prusa3d/libbgcode/blob/main/doc/specifications.md
Supports v1, CRC32, Deflate, Heatshrink (11/4 and 12/4), and MeatPack.
"""
from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path


def _heatshrink(data: bytes, size: int, window: int) -> bytes:
    position = 0
    output = bytearray()

    def bits(count):
        nonlocal position
        if position + count > len(data) * 8:
            raise ValueError('Truncated Heatshrink stream')
        value = 0
        for _ in range(count):
            value = (value << 1) | ((data[position // 8] >> (7 - position % 8)) & 1)
            position += 1
        return value

    while len(output) < size:
        if bits(1):
            output.append(bits(8))
        else:
            distance, count = bits(window) + 1, bits(4) + 1
            if len(output) + count > size:
                raise ValueError('Heatshrink output exceeds declared size')
            for _ in range(count):
                # Heatshrink starts with a zero-filled dictionary.
                output.append(output[-distance] if distance <= len(output) else 0)
    if len(data) * 8 - position > 7 or any(
        (data[i // 8] >> (7 - i % 8)) & 1 for i in range(position, len(data) * 8)
    ):
        raise ValueError('Invalid Heatshrink padding')
    return bytes(output)


def _meatpack(data: bytes) -> str:
    output = bytearray()
    packed = False
    no_spaces = False
    i = 0
    table = b'0123456789. \nGX'
    while i < len(data):
        if data[i:i + 2] == b'\xff\xff':
            if i + 2 >= len(data):
                raise ValueError('Truncated MeatPack command')
            command = data[i + 2]
            if command == 251:
                packed = True
            elif command in (250, 249):
                packed = False
            elif command in (247, 246):
                no_spaces = command == 247
            elif command != 248:
                raise ValueError(f'Unknown MeatPack command {command}')
            i += 3
            continue
        value = data[i]
        i += 1
        if not packed:
            output.append(value)
            continue
        low, high = value & 15, value >> 4
        for nibble in (low, high):
            if nibble == 15:
                if i >= len(data):
                    raise ValueError('Truncated MeatPack literal')
                char = data[i]
                i += 1
            else:
                char = ord('E') if nibble == 11 and no_spaces else table[nibble]
            output.append(char)
            if char == 10:
                break
    # MeatPack removes spaces from G commands. Restore word boundaries so E
    # extrusion words cannot be mistaken for a numeric exponent in X/Y values.
    lines = output.decode('utf-8').splitlines(keepends=True)
    return ''.join(re.sub(r'(?<![ \n])([XYZEFIJRSPWHCA])', r' \1', line)
                   if re.match(r'^G\d', line) else line for line in lines)


def decode_binary(data: bytes) -> str:
    """Validate every block checksum before returning any decoded commands."""
    if len(data) < 10:
        raise ValueError('Truncated binary G-code header')
    magic, version, checksum = struct.unpack_from('<4sIH', data)
    if magic != b'GCDE' or version != 1 or checksum not in (0, 1):
        raise ValueError('Unsupported binary G-code header')
    position = 10
    commands = []
    while position < len(data):
        start = position

        def take(size):
            nonlocal position
            end = position + size
            if end > len(data):
                raise ValueError(f'Truncated binary G-code block at byte {start}')
            result = data[position:end]
            position = end
            return result

        kind, compression, size = struct.unpack('<HHI', take(8))
        if kind not in range(6) or compression not in range(4):
            raise ValueError(f'Unsupported binary block {kind}/{compression}')
        stored_size = struct.unpack('<I', take(4))[0] if compression else size
        parameters = take(6 if kind == 5 else 2)
        payload = take(stored_size)
        if checksum:
            expected = zlib.crc32(data[start:position])
            if struct.unpack('<I', take(4))[0] != expected:
                raise ValueError(f'CRC32 mismatch at byte {start}')
        if kind != 1:
            continue
        if compression == 1:
            payload = zlib.decompress(payload)
        elif compression in (2, 3):
            payload = _heatshrink(payload, size, 11 if compression == 2 else 12)
        if len(payload) != size:
            raise ValueError(f'Incorrect uncompressed block size at byte {start}')
        encoding = struct.unpack('<H', parameters)[0]
        if encoding == 0:
            commands.append(payload.decode('utf-8'))
        elif encoding in (1, 2):
            commands.append(_meatpack(payload))
        else:
            raise ValueError(f'Unsupported G-code encoding {encoding}')
    if not commands:
        raise ValueError('Binary file contains no G-code blocks')
    return ''.join(commands)


def read_gcode(path: Path) -> str:
    path = Path(path)
    data = path.read_bytes()
    if data.startswith(b'GCDE') or path.suffix.lower() == '.bgcode':
        try:
            return decode_binary(data)
        except (ValueError, zlib.error, UnicodeError) as error:
            raise ValueError(f'{path}: {error}') from error
    return data.decode('utf-8-sig')
