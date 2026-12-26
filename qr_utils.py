"""Harici paket gerektirmeyen standart ISO/IEC 18004 QR Kod (Byte Mode, ECC-L) üretici.

PIL (Pillow) kullanarak çevrimdışı ortamda taranabilir PNG QR kodları üretir.
"""

from __future__ import annotations

import io
from PIL import Image

# QR Version 1..6 kapasite ve Reed-Solomon ECC-L parametreleri:
# version: (size, total_data_codewords, ecc_codewords_per_block, num_blocks, alignment_centers)
_QR_VERSIONS: dict[int, tuple[int, int, int, int, list[int]]] = {
    1: (21, 19, 7, 1, []),
    2: (25, 34, 10, 1, [6, 18]),
    3: (29, 55, 15, 1, [6, 22]),
    4: (33, 80, 20, 1, [6, 26]),
    5: (37, 108, 26, 1, [6, 30]),
    6: (41, 136, 18, 2, [6, 34]),
}

_EXP = [0] * 512
_LOG = [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def _rs_generator_poly(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        next_poly = [0] * (len(poly) + 1)
        factor = _EXP[i]
        for j, coef in enumerate(poly):
            next_poly[j] ^= coef
            next_poly[j + 1] ^= _gf_mul(coef, factor)
        poly = next_poly
    return poly


def _rs_encode(data: list[int], ecc_len: int) -> list[int]:
    gen = _rs_generator_poly(ecc_len)
    reg = [0] * ecc_len
    for byte in data:
        factor = byte ^ reg[0]
        reg = reg[1:] + [0]
        for i in range(ecc_len):
            reg[i] ^= _gf_mul(gen[i + 1], factor)
    return reg


def _encode_bytes(payload: bytes) -> tuple[int, list[int]]:
    ver = 0
    for v, (_, cap, _, _, _) in _QR_VERSIONS.items():
        # Byte mode header: 4 bits mode (0100) + 8 bits length = 12 bits -> fits cap - 2 bytes
        if len(payload) + 2 <= cap:
            ver = v
            break
    if ver == 0:
        raise ValueError("QR kod metni çok uzun (maksimum ~130 bayt desteklenir).")

    _, total_data, ecc_per_block, num_blocks, _ = _QR_VERSIONS[ver]
    bits: list[int] = [0, 1, 0, 0]  # Byte mode = 0100
    for i in range(7, -1, -1):
        bits.append((len(payload) >> i) & 1)
    for b in payload:
        for i in range(7, -1, -1):
            bits.append((b >> i) & 1)

    max_bits = total_data * 8
    for _ in range(min(4, max_bits - len(bits))):
        bits.append(0)
    while len(bits) % 8 != 0:
        bits.append(0)

    codewords = [
        sum(bits[i + j] << (7 - j) for j in range(8))
        for i in range(0, len(bits), 8)
    ]
    pad_bytes = [0xEC, 0x11]
    idx = 0
    while len(codewords) < total_data:
        codewords.append(pad_bytes[idx % 2])
        idx += 1

    block_size = total_data // num_blocks
    data_blocks: list[list[int]] = []
    ecc_blocks: list[list[int]] = []
    for b_idx in range(num_blocks):
        blk = codewords[b_idx * block_size : (b_idx + 1) * block_size]
        data_blocks.append(blk)
        ecc_blocks.append(_rs_encode(blk, ecc_per_block))

    interleaved: list[int] = []
    for i in range(block_size):
        for blk in data_blocks:
            interleaved.append(blk[i])
    for i in range(ecc_per_block):
        for eblk in ecc_blocks:
            interleaved.append(eblk[i])

    out_bits: list[int] = []
    for cw in interleaved:
        for i in range(7, -1, -1):
            out_bits.append((cw >> i) & 1)
    # Remainder bits for v2..6 = 7 bits
    if ver >= 2:
        out_bits.extend([0] * 7)
    return ver, out_bits


def _format_bits(ecc_level_bits: int, mask_id: int) -> list[int]:
    data = ((ecc_level_bits & 0b11) << 3) | (mask_id & 0b111)
    rem = data << 10
    for i in range(4, -1, -1):
        if rem & (1 << (i + 10)):
            rem ^= 0x537 << i
    val = ((data << 10) | rem) ^ 0x5412
    return [(val >> i) & 1 for i in range(14, -1, -1)]


def generate_qr_matrix(text: str) -> list[list[int]]:
    """Verilen URL veya metin için 0/1 QR matrisi döndürür."""
    payload = text.encode("utf-8")
    ver, bit_stream = _encode_bytes(payload)
    size, _, _, _, align_centers = _QR_VERSIONS[ver]

    matrix = [[0] * size for _ in range(size)]
    reserved = [[False] * size for _ in range(size)]

    def set_func(r: int, c: int, val: int) -> None:
        if 0 <= r < size and 0 <= c < size:
            matrix[r][c] = val
            reserved[r][c] = True

    def place_finder(top: int, left: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = top + dr, left + dc
                if 0 <= r < size and 0 <= c < size:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    on_border = dr in (0, 6) or dc in (0, 6)
                    in_core = 2 <= dr <= 4 and 2 <= dc <= 4
                    set_func(r, c, 1 if (in_outer and (on_border or in_core)) else 0)

    place_finder(0, 0)
    place_finder(0, size - 7)
    place_finder(size - 7, 0)

    for i in range(8, size - 8):
        if not reserved[6][i]:
            set_func(6, i, 1 if i % 2 == 0 else 0)
        if not reserved[i][6]:
            set_func(i, 6, 1 if i % 2 == 0 else 0)

    for r_c in align_centers:
        for c_c in align_centers:
            if reserved[r_c][c_c]:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    val = 1 if (abs(dr) == 2 or abs(dc) == 2 or (dr == 0 and dc == 0)) else 0
                    set_func(r_c + dr, c_c + dc, val)

    # Dark module
    set_func(size - 8, 8, 1)

    # Reserve format info areas
    for i in range(9):
        if not reserved[8][i]:
            reserved[8][i] = True
        if not reserved[i][8]:
            reserved[i][8] = True
    for i in range(8):
        reserved[8][size - 1 - i] = True
        reserved[size - 1 - i][8] = True

    # Place data bits (zigzag right-to-left) with Mask 0: (r + c) % 2 == 0
    bit_idx = 0
    upward = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        row_iter = range(size - 1, -1, -1) if upward else range(size)
        for r in row_iter:
            for dc in (0, -1):
                c = col + dc
                if not reserved[r][c]:
                    bit = bit_stream[bit_idx] if bit_idx < len(bit_stream) else 0
                    bit_idx += 1
                    if (r + c) % 2 == 0:
                        bit ^= 1
                    matrix[r][c] = bit
        upward = not upward
        col -= 2

    # Format info: ECC Level L = 01, Mask = 000
    fmt = _format_bits(0b01, 0)
    # fmt[0] is MSB (bit 14), fmt[14] is LSB (bit 0)
    # Around top-left
    tl_coords_r = [8, 8, 8, 8, 8, 8, 8, 8, 7, 5, 4, 3, 2, 1, 0]
    tl_coords_c = [0, 1, 2, 3, 4, 5, 7, 8, 8, 8, 8, 8, 8, 8, 8]
    for i in range(15):
        # bit 14..0 -> fmt[0..14]
        matrix[tl_coords_r[i]][tl_coords_c[i]] = fmt[i]

    for i in range(7):
        matrix[size - 1 - i][8] = fmt[i]
    for i in range(7, 15):
        matrix[8][size - 15 + i] = fmt[i]

    return matrix


def generate_qr_image(text: str, box_size: int = 8, border: int = 4) -> Image.Image:
    """Metin veya URL'den PIL Image nesnesi olarak QR kod üretir."""
    mat = generate_qr_matrix(text)
    n = len(mat)
    total = (n + 2 * border) * box_size
    img = Image.new("RGB", (total, total), "white")
    pixels = img.load()
    for r in range(n):
        for c in range(n):
            if mat[r][c]:
                y0 = (r + border) * box_size
                x0 = (c + border) * box_size
                for dy in range(box_size):
                    for dx in range(box_size):
                        pixels[x0 + dx, y0 + dy] = (15, 23, 42)
    return img


def qr_png_bytes(text: str, box_size: int = 8, border: int = 4) -> bytes:
    """QR kodu PNG bayt dizisi olarak döndürür."""
    img = generate_qr_image(text, box_size=box_size, border=border)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
