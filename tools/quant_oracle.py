"""Independent ggml block-quant reference oracle (GPU-free, stdlib only).

Covers the formats decoded and dotted by ``libs/gguf_quant``: Q4_K, Q5_K,
Q6_K and Q8_0.  The layout formulas follow ggml's block definitions and are
kept independent of the Blood implementation (and of the Blood oracle in
``libs/gguf_quant/quant_oracle.blood``) so a broken scale decode cannot pass
both sides silently.

Run ``python3 tools/quant_oracle.py`` to print the deterministic fixture
constants pinned by ``libs/gguf_quant/quant_oracle_tests.blood``.
"""

import struct

Q4K_BLOCK_BYTES, Q4K_BLOCK_ELEMS = 144, 256
Q5K_BLOCK_BYTES, Q5K_BLOCK_ELEMS = 176, 256
Q6K_BLOCK_BYTES, Q6K_BLOCK_ELEMS = 210, 256
Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS = 34, 32

FIXTURE_X_HALVES = [
    0x3C00, 0xBC00, 0x3800, 0xB800,
    0x3400, 0x0001, 0x0400, 0x3555,
]


def f16_value(h):
    """IEEE binary16 bits to float; Inf/NaN raise like the Blood decoder."""
    sign = (h >> 15) & 1
    exp = (h >> 10) & 31
    frac = h & 1023
    if exp == 31:
        raise ValueError('non-finite half')
    if exp == 0:
        mag = frac * (2.0 ** -24)
    else:
        mag = (1024 + frac) * (2.0 ** (exp - 25))
    return -mag if sign else mag


def q4k_scale_min(scales, j):
    """Unpack 6-bit sub-block scale/min j (0..7) from 12 packed bytes."""
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    d = (scales[j + 4] & 15) | ((scales[j - 4] >> 6) << 4)
    m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return d, m


def q4k_dequant(block, k):
    if len(block) < Q4K_BLOCK_BYTES or not 0 <= k < Q4K_BLOCK_ELEMS:
        raise ValueError('q4k bounds')
    d = f16_value(block[0] | (block[1] << 8))
    dmin = f16_value(block[2] | (block[3] << 8))
    sub, l = k // 32, k % 32
    sc, mn = q4k_scale_min(block[4:16], sub)
    qb = block[16 + 32 * (sub // 2) + l]
    q = (qb & 15) if sub % 2 == 0 else (qb >> 4)
    return d * sc * q - dmin * mn


def q5k_dequant(block, k):
    if len(block) < Q5K_BLOCK_BYTES or not 0 <= k < Q5K_BLOCK_ELEMS:
        raise ValueError('q5k bounds')
    d = f16_value(block[0] | (block[1] << 8))
    dmin = f16_value(block[2] | (block[3] << 8))
    sub, l = k // 32, k % 32
    sc, mn = q4k_scale_min(block[4:16], sub)
    qb = block[48 + 32 * (sub // 2) + l]
    q4 = (qb & 15) if sub % 2 == 0 else (qb >> 4)
    q5 = (block[16 + l] >> sub) & 1
    return d * sc * (q4 | (q5 << 4)) - dmin * mn


def q6k_dequant(block, k):
    if len(block) < Q6K_BLOCK_BYTES or not 0 <= k < Q6K_BLOCK_ELEMS:
        raise ValueError('q6k bounds')
    d = f16_value(block[208] | (block[209] << 8))
    hb = k // 128
    kk = k % 128
    g, l = kk // 32, kk % 32
    isub = l // 16
    qb = block[hb * 64 + 32 * (g % 2) + l]
    nibble = qb if g < 2 else (qb >> 4)
    qhi = (block[128 + hb * 32 + l] >> (2 * g)) & 3
    q = (nibble & 15) | (qhi << 4)
    sc = block[192 + hb * 8 + 2 * g + isub]
    if sc >= 128:
        sc -= 256
    return d * sc * (q - 32)


def q8_0_dequant(block, k):
    if len(block) < Q8_0_BLOCK_BYTES or not 0 <= k < Q8_0_BLOCK_ELEMS:
        raise ValueError('q8_0 bounds')
    d = f16_value(block[0] | (block[1] << 8))
    code = block[2 + k]
    if code >= 128:
        code -= 256
    return d * code


def fixture_bytes(n, seed):
    """Same deterministic byte formula as ``or_fixture_bytes`` in Blood."""
    return bytes((seed * 97 + i * 73 + (i * i) * 11) % 251 for i in range(n))


def fixture_x_bits(n, seed):
    return [FIXTURE_X_HALVES[(seed + i) % len(FIXTURE_X_HALVES)] for i in range(n)]


def put_half(data, at, h):
    data[at] = h & 255
    data[at + 1] = (h >> 8) & 255


def fixture_blocks():
    """Deterministic blocks and activations pinned by the Blood oracle tests."""
    q4 = bytearray(fixture_bytes(Q4K_BLOCK_BYTES, 1))
    put_half(q4, 0, 0x3C00)
    put_half(q4, 2, 0x3400)
    q5 = bytearray(fixture_bytes(Q5K_BLOCK_BYTES, 2))
    put_half(q5, 0, 0x3C00)
    put_half(q5, 2, 0xB800)
    q6 = bytearray(fixture_bytes(Q6K_BLOCK_BYTES, 3))
    put_half(q6, 208, 0x3C00)
    q8 = bytearray(fixture_bytes(Q8_0_BLOCK_BYTES, 4))
    put_half(q8, 0, 0xB800)
    return bytes(q4), bytes(q5), bytes(q6), bytes(q8)


def fixture_vectors():
    """Sample decode values and row dots compared with the Blood library."""
    q4, q5, q6, q8 = fixture_blocks()
    q4_x = fixture_x_bits(256, 7)
    q5_x = fixture_x_bits(256, 9)
    q6_x = fixture_x_bits(256, 11)
    q8_x = fixture_x_bits(32, 13)

    def sample(dec, block, positions):
        return [(k, dec(block, k)) for k in positions]

    def dot_abs(dec, block, xs, elems):
        acc = 0.0
        mag = 0.0
        for k in range(elems):
            p = dec(block, k) * f16_value(xs[k])
            acc += p
            mag += abs(p)
        return acc, mag

    return {
        'q4k': {
            'positions': [0, 1, 31, 32, 127, 128, 207, 255],
            'samples': sample(q4k_dequant, q4, [0, 1, 31, 32, 127, 128, 207, 255]),
            'dot_abs': dot_abs(q4k_dequant, q4, q4_x, 256),
        },
        'q5k': {
            'positions': [0, 1, 31, 32, 127, 128, 207, 255],
            'samples': sample(q5k_dequant, q5, [0, 1, 31, 32, 127, 128, 207, 255]),
            'dot_abs': dot_abs(q5k_dequant, q5, q5_x, 256),
        },
        'q6k': {
            'positions': [0, 1, 31, 32, 127, 128, 207, 255],
            'samples': sample(q6k_dequant, q6, [0, 1, 31, 32, 127, 128, 207, 255]),
            'dot_abs': dot_abs(q6k_dequant, q6, q6_x, 256),
        },
        'q8_0': {
            'positions': [0, 1, 15, 16, 31],
            'samples': sample(q8_0_dequant, q8, [0, 1, 15, 16, 31]),
            'dot_abs': dot_abs(q8_0_dequant, q8, q8_x, 32),
        },
    }


def main():
    for name, vec in fixture_vectors().items():
        print(name)
        for k, value in vec['samples']:
            print(f'  k={k}: {value!r}')
        acc, mag = vec['dot_abs']
        print(f'  dot_abs: ({acc!r}, {mag!r})')


if __name__ == '__main__':
    main()
