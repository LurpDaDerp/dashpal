"""The Bluetooth link's cryptography (firmware/xiao_esp32s3_sense/main/ble_crypto_mbedtls.c over mbedTLS, ble_crypto.h) on the
host: X25519 against RFC 7748 (section 5.2 and the section 6.1 exchange) with low-order points refused, HKDF-SHA-256 against
RFC 5869, HMAC-SHA-256 against RFC 4231, AES-128-GCM against the McGrew-Viega test cases 3 and 4, and random cases of each
against the independent `cryptography` package (skipped without it), plus a flipped tag bit, the constant-time compare and
CRC-32."""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import random
import unittest

from tests.ble_host_build import build

h = bytes.fromhex
RAND = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t)
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(str(build("libble_crypto.so")))
        B, S, P = ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p
        L.bc_x25519_keypair.argtypes = [RAND, P, B, B]
        L.bc_x25519_public.argtypes = [B, B]
        L.bc_x25519.argtypes = [B, B, B]
        L.bc_sha256.argtypes = [B, S, B]
        L.bc_hmac_sha256.argtypes = [B, S, B, S, B]
        L.bc_hkdf_sha256.argtypes = [B, S, B, S, B, S, B, S]
        L.bc_gcm_seal.argtypes = [B, B, B, S, B, S, B, B]
        L.bc_gcm_open.argtypes = [B, B, B, S, B, S, B, B]
        L.bc_ct_eq.argtypes = [B, B, S]
        L.bc_crc32.argtypes = [B, S]
        L.bc_crc32.restype = ctypes.c_uint32
        for fn in ("bc_x25519_keypair", "bc_x25519_public", "bc_x25519", "bc_hkdf_sha256", "bc_gcm_seal", "bc_gcm_open", "bc_ct_eq"):
            getattr(L, fn).restype = ctypes.c_int
        _LIB = L
    return _LIB


def x25519(k: bytes, u: bytes) -> bytes | None:
    out = ctypes.create_string_buffer(32)
    return out.raw if lib().bc_x25519(out, k, u) == 0 else None


def public(k: bytes) -> bytes:
    out = ctypes.create_string_buffer(32)
    assert lib().bc_x25519_public(k, out) == 0
    return out.raw


def hkdf(salt: bytes, ikm: bytes, info: bytes, n: int) -> bytes | None:
    out = ctypes.create_string_buffer(max(1, n))
    return out.raw[:n] if lib().bc_hkdf_sha256(salt, len(salt), ikm, len(ikm), info, len(info), out, n) == 0 else None


def mac(key: bytes, data: bytes) -> bytes:
    out = ctypes.create_string_buffer(32)
    lib().bc_hmac_sha256(key, len(key), data, len(data), out)
    return out.raw


def seal(key: bytes, nonce: bytes, aad: bytes, pt: bytes) -> bytes:
    out, tag = ctypes.create_string_buffer(max(1, len(pt))), ctypes.create_string_buffer(16)
    assert lib().bc_gcm_seal(key, nonce, aad, len(aad), pt, len(pt), out, tag) == 0
    return out.raw[:len(pt)] + tag.raw


def gopen(key: bytes, nonce: bytes, aad: bytes, ct_tag: bytes) -> bytes | None:
    ct, tag = ct_tag[:-16], ct_tag[-16:]
    out = ctypes.create_string_buffer(b"\xee" * max(1, len(ct)))
    rc = lib().bc_gcm_open(key, nonce, aad, len(aad), ct, len(ct), tag, out)
    if rc != 0:
        assert out.raw[:len(ct)] == bytes(len(ct)), "a failed open leaves no plaintext behind"
        return None
    return out.raw[:len(ct)]


class Rfc(unittest.TestCase):
    def test_x25519_rfc7748_5_2(self):
        self.assertEqual(x25519(h("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4"),
                                h("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c")).hex(),
                         "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552")
        self.assertEqual(x25519(h("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d"),
                                h("e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493")).hex(),   # bit 255 set: ignored
                         "95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957")

    def test_x25519_rfc7748_6_1(self):
        a = h("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
        b = h("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
        self.assertEqual(public(a).hex(), "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a")
        self.assertEqual(public(b).hex(), "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f")
        k = "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
        self.assertEqual(x25519(a, public(b)).hex(), k)
        self.assertEqual(x25519(b, public(a)).hex(), k)

    def test_x25519_refuses_low_order_points(self):
        k = h("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
        p = 2 ** 255 - 19
        points = [u.to_bytes(32, "little") for u in (0, 1, p - 1, p, p + 1)]
        points += [h("e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800"),   # order 8 (cr.yp.to/ecdh.html)
                   h("5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157")]
        for u in points:
            with self.subTest(u=u.hex()):
                self.assertIsNone(x25519(k, u))
                out = ctypes.create_string_buffer(32)
                self.assertEqual(lib().bc_x25519(out, k, u), -1)          # refused (-2 is kept for an internal error)

    def test_hkdf_rfc5869(self):
        self.assertEqual(hkdf(bytes(range(13)), b"\x0b" * 22, bytes(range(0xF0, 0xFA)), 42).hex(),
                         "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865")   # case 1
        self.assertEqual(hkdf(b"", b"\x0b" * 22, b"", 42).hex(),
                         "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8")   # case 3
        self.assertIsNone(hkdf(b"s", b"k", b"", 255 * 32 + 1))

    def test_hmac_rfc4231(self):
        for key, data, want in ((b"\x0b" * 20, b"Hi There", "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"),
                                (b"Jefe", b"what do ya want for nothing?", "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"),
                                (b"\xaa" * 20, b"\xdd" * 50, "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe"),
                                (bytes(range(1, 26)), b"\xcd" * 50, "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b")):
            with self.subTest(want=want[:8]):
                self.assertEqual(mac(key, data).hex(), want)

    def test_gcm_mcgrew_viega_3_and_4(self):
        k, iv = h("feffe9928665731c6d6a8f9467308308"), h("cafebabefacedbaddecaf888")
        p = h("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255")
        c = h("42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091473f5985")
        self.assertEqual(seal(k, iv, b"", p), c + h("4d5c2af327cd64a62cf35abd2ba6fab4"))
        aad = h("feedfacedeadbeeffeedfacedeadbeefabaddad2")
        self.assertEqual(seal(k, iv, aad, p[:60]), c[:60] + h("5bc94fbc3221a5db94fae95ae7121a47"))
        self.assertEqual(gopen(k, iv, aad, c[:60] + h("5bc94fbc3221a5db94fae95ae7121a47")), p[:60])

    def test_a_flipped_bit_anywhere_fails(self):
        k, iv, aad, pt = bytes(16), bytes(12), b"\x02\x01", b"\x81\x01" + bytes(14)
        ct = seal(k, iv, aad, pt)
        self.assertEqual(gopen(k, iv, aad, ct), pt)
        for i in range(len(ct)):
            bad = bytearray(ct)
            bad[i] ^= 0x01
            self.assertIsNone(gopen(k, iv, aad, bytes(bad)))
        self.assertIsNone(gopen(k, iv, b"\x02\x02", ct))          # the other direction's aad
        self.assertIsNone(gopen(bytes([1]) + bytes(15), iv, aad, ct))

    def test_ct_eq_and_crc32(self):
        self.assertEqual(lib().bc_ct_eq(b"abcd", b"abcd", 4), 1)
        self.assertEqual(lib().bc_ct_eq(b"abcd", b"abce", 4), 0)
        self.assertEqual(lib().bc_ct_eq(b"xbcd", b"abcd", 4), 0)
        self.assertEqual(lib().bc_ct_eq(b"", b"", 0), 1)
        self.assertEqual(lib().bc_crc32(b"123456789", 9), 0xCBF43926)
        self.assertEqual(lib().bc_crc32(b"", 0), 0)

    def test_keypair_draws_from_the_callback(self):
        drawn = []

        def fill(_u, out, n):
            for i in range(n):
                out[i] = (7 * i + 3) & 0xFF
            drawn.append(n)

        cb = RAND(fill)
        priv, pub = ctypes.create_string_buffer(32), ctypes.create_string_buffer(32)
        self.assertEqual(lib().bc_x25519_keypair(cb, None, priv, pub), 0)
        self.assertEqual(drawn, [32])
        self.assertEqual(priv.raw, bytes((7 * i + 3) & 0xFF for i in range(32)))
        self.assertEqual(pub.raw, public(priv.raw))


class AgainstCryptography(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import cryptography  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("the cryptography package is not installed (pip install cryptography)")

    def test_random_gcm(self):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        rng = random.Random(11)
        for _ in range(500):
            k, iv = rng.randbytes(16), rng.randbytes(12)
            aad, pt = rng.randbytes(rng.randrange(0, 21)), rng.randbytes(rng.randrange(0, 41))
            want = AESGCM(k).encrypt(iv, pt, aad or None)
            self.assertEqual(seal(k, iv, aad, pt), want)
            self.assertEqual(gopen(k, iv, aad, want), pt)

    def test_random_hmac_and_hkdf(self):
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
        rng = random.Random(12)
        for _ in range(500):
            key, data = rng.randbytes(rng.randrange(0, 80)), rng.randbytes(rng.randrange(0, 200))
            self.assertEqual(mac(key, data), hmac.new(key, data, hashlib.sha256).digest())
            salt, ikm, info = rng.randbytes(rng.randrange(0, 40)), rng.randbytes(rng.randrange(1, 40)), rng.randbytes(rng.randrange(0, 60))
            n = rng.randrange(1, 100)
            self.assertEqual(hkdf(salt, ikm, info, n), HKDF(hashes.SHA256(), n, salt or None, info).derive(ikm))

    def test_random_x25519(self):
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
        rng = random.Random(13)
        raw = (serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        for _ in range(100):
            a, b = rng.randbytes(32), rng.randbytes(32)
            ka, kb = X25519PrivateKey.from_private_bytes(a), X25519PrivateKey.from_private_bytes(b)
            self.assertEqual(public(a), ka.public_key().public_bytes(*raw))
            self.assertEqual(x25519(a, public(b)), ka.exchange(kb.public_key()))


if __name__ == "__main__":
    unittest.main()
