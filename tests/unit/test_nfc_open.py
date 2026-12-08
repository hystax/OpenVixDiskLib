# Copyright 2026 Cloudbase Solutions Srl
# All Rights Reserved.

"""Unit tests for the OPEN_FILE reply parsing in ``nfc_open``."""

import struct
from unittest import mock

import pytest

from openvixdisklib import nfc_open


class _FakeSocket:
    """A minimal socket stand-in that replays scripted bytes for recv_into."""

    def __init__(self, replies: bytes = b"") -> None:
        self._replies = replies
        self.sent: list[bytes] = []

    def sendall(self, data: bytes) -> None:
        self.sent.append(bytes(data))

    def recv_into(self, buffer: memoryview, nbytes: int = 0, flags: int = 0) -> int:
        del nbytes, flags
        n = min(len(buffer), len(self._replies))
        buffer[:n] = self._replies[:n]
        self._replies = self._replies[n:]
        return n

    def close(self) -> None:
        pass


def _open_reply_body(
    handle: int = 0x1234,
    file_type: int = nfc_open.NFC_DISK,
    flags: int = nfc_open.NFC_OPEN_FLAGS_READ_ONLY,
    capacity_bytes: int = 17179869184,
    sector_size: int = 512,
    cylinders: int = 2088,
    heads: int = 255,
    sectors: int = 63,
) -> bytes:
    """Build a synthetic 60-byte OPEN_FILE reply payload."""
    body = bytearray(60)
    struct.pack_into("<QII", body, 8, handle, file_type, flags)
    struct.pack_into("<Q", body, 28, capacity_bytes)
    struct.pack_into("<I", body, 36, sector_size)
    struct.pack_into("<III", body, 40, cylinders, heads, sectors)
    return bytes(body)


class TestDecodeAllocatedBitmap:
    def test_merges_contiguous_runs(self) -> None:
        """Contiguous set bits become one run; gaps split into separate ones."""
        # chunks: 1,1,1,1,0,0,0,0,1,1 (10 chunks -> 2 bytes, LSB-first)
        bitmap = bytes([0b00001111, 0b00000011])
        blocks = nfc_open._decode_allocated_bitmap(
            bitmap, chunk_count=10, start_sector=1000, chunk_size_sectors=128
        )
        assert blocks == (
            nfc_open.AllocatedBlock(offset=1000, length=4 * 128),
            nfc_open.AllocatedBlock(offset=1000 + 8 * 128, length=2 * 128),
        )

    def test_all_zero_bitmap_returns_no_blocks(self) -> None:
        """A bitmap with no set bits produces an empty result."""
        blocks = nfc_open._decode_allocated_bitmap(
            bytes(4), chunk_count=16, start_sector=0, chunk_size_sectors=128
        )
        assert blocks == ()

    def test_run_extending_to_the_end_is_closed(self) -> None:
        """A run of set bits reaching the last chunk is still reported."""
        # chunks: 0,1,1,1 (4 chunks, 1 byte; only lower nibble meaningful)
        bitmap = bytes([0b00001110])
        blocks = nfc_open._decode_allocated_bitmap(
            bitmap, chunk_count=4, start_sector=0, chunk_size_sectors=1
        )
        assert blocks == (nfc_open.AllocatedBlock(offset=1, length=3),)

    def test_ignores_bits_beyond_chunk_count(self) -> None:
        """Padding bits past chunk_count (from 4-byte reply alignment) are unused."""
        # 2 real chunks (both set) + 2 padding bytes with garbage bits set.
        bitmap = bytes([0b00000011, 0xFF, 0xFF, 0xFF])
        blocks = nfc_open._decode_allocated_bitmap(
            bitmap, chunk_count=2, start_sector=0, chunk_size_sectors=128
        )
        assert blocks == (nfc_open.AllocatedBlock(offset=0, length=256),)


class TestQueryAllocatedBlocksValidation:
    def _disk(self) -> nfc_open.NfcDisk:
        return nfc_open.NfcDisk(
            sock=_FakeSocket(), path="[ds] a.vmdk", handle=1, sector_size=512
        )

    def test_num_sectors_not_a_multiple_raises(self) -> None:
        with pytest.raises(ValueError, match="num_sectors must be a multiple"):
            self._disk().query_allocated_blocks(0, 100, chunk_size_sectors=128)

    def test_start_sector_not_a_multiple_raises(self) -> None:
        with pytest.raises(ValueError, match="start_sector must be a multiple"):
            self._disk().query_allocated_blocks(100, 128, chunk_size_sectors=128)


def _ddb_get_reply(op_id: int, value: bytes | None) -> bytes:
    """Build a scripted DDB_GET reply: header + 16-byte body + value extra."""
    value_length = len(value) if value is not None else 0
    body = bytes(12) + struct.pack("<I", value_length)
    return (
        nfc_open._pack_aio_hdr(nfc_open.NFC_AIO_MSG_DDB_GET, 16, op_id)
        + body
        + (value or b"")
    )


class TestDdbGet:
    def _disk(self, replies: bytes) -> nfc_open.NfcDisk:
        return nfc_open.NfcDisk(
            sock=_FakeSocket(replies),
            path="[ds] a.vmdk",
            handle=0x1234,
            sector_size=512,
        )

    def test_found_key_returns_decoded_value(self) -> None:
        disk = self._disk(_ddb_get_reply(op_id=0, value=b"lsilogic"))
        assert disk.ddb_get("adapterType") == "lsilogic"

    def test_missing_key_returns_none(self) -> None:
        disk = self._disk(_ddb_get_reply(op_id=0, value=None))
        assert disk.ddb_get("resumeConsolidateSector") is None

    def test_sends_handle_and_key_length_in_request(self) -> None:
        sock = _FakeSocket(_ddb_get_reply(op_id=0, value=b"63"))
        disk = nfc_open.NfcDisk(
            sock=sock, path="[ds] a.vmdk", handle=0x1234, sector_size=512
        )
        disk.ddb_get("geometry.sectors")
        (sent,) = sock.sent
        # header(16) + handle(8) + key_len(4) + reserved(4) + key bytes
        handle, key_len, reserved = struct.unpack_from("<QII", sent, 16)
        assert handle == 0x1234
        assert key_len == len("geometry.sectors")
        assert reserved == 0
        assert sent[16 + 16 :] == b"geometry.sectors"


class TestQueryFullInfo:
    def _disk_with_replies(self, values: dict[str, bytes | None]) -> nfc_open.NfcDisk:
        # query_full_info calls ddb_get for biosCylinders, biosHeads,
        # biosSectors, adapterType, uuid, in that order.
        keys = [
            "geometry.biosCylinders",
            "geometry.biosHeads",
            "geometry.biosSectors",
            "adapterType",
            "uuid",
        ]
        replies = b"".join(
            _ddb_get_reply(op_id=i, value=values.get(k)) for i, k in enumerate(keys)
        )
        disk = nfc_open.NfcDisk(
            sock=_FakeSocket(replies), path="[ds] a.vmdk", handle=1, sector_size=512
        )
        disk.info = nfc_open.DiskInfo(
            capacity_sectors=1024,
            phys_geo=nfc_open.DiskGeometry(cylinders=10, heads=20, sectors=30),
        )
        return disk

    def test_combines_open_file_info_with_ddb_values(self) -> None:
        disk = self._disk_with_replies(
            {
                "geometry.biosCylinders": b"100",
                "geometry.biosHeads": b"200",
                "geometry.biosSectors": b"63",
                "adapterType": b"lsilogic",
                "uuid": b"some-uuid",
            }
        )
        info = disk.query_full_info()
        assert info.capacity_sectors == 1024
        assert info.phys_geo == nfc_open.DiskGeometry(
            cylinders=10, heads=20, sectors=30
        )
        assert info.bios_geo == nfc_open.DiskGeometry(
            cylinders=100, heads=200, sectors=63
        )
        assert info.adapter_type == "lsilogic"
        assert info.uuid == "some-uuid"

    def test_missing_ddb_keys_fall_back_to_defaults(self) -> None:
        disk = self._disk_with_replies({})
        info = disk.query_full_info()
        assert info.bios_geo == nfc_open.DiskGeometry(cylinders=0, heads=0, sectors=0)
        assert info.adapter_type is None
        assert info.uuid is None


class TestParseOpenReply:
    def test_parses_handle_capacity_and_geometry(self) -> None:
        """Capacity (offset 28, bytes) and physGeo (40/44/48) are extracted."""
        body = _open_reply_body()
        handle, sector_size, info = nfc_open._parse_open_reply(body)
        assert handle == 0x1234
        assert sector_size == 512
        assert info.capacity_sectors == 17179869184 // 512
        assert info.phys_geo == nfc_open.DiskGeometry(
            cylinders=2088, heads=255, sectors=63
        )

    def test_zero_sector_size_falls_back_and_still_divides_capacity(self) -> None:
        """A zero sector_size falls back to NFC_SECTOR_SIZE for both uses."""
        body = _open_reply_body(sector_size=0, capacity_bytes=1024 * 512)
        _handle, sector_size, info = nfc_open._parse_open_reply(body)
        assert sector_size == nfc_open.NFC_SECTOR_SIZE
        assert info.capacity_sectors == (1024 * 512) // nfc_open.NFC_SECTOR_SIZE

    def test_wrong_file_type_raises(self) -> None:
        """A non-NFC_DISK file type is rejected."""
        body = _open_reply_body(file_type=99)
        with pytest.raises(nfc_open.NfcProtocolError, match="file type 99"):
            nfc_open._parse_open_reply(body)

    def test_short_body_raises(self) -> None:
        """A reply shorter than the physGeo fields is rejected."""
        with pytest.raises(nfc_open.NfcProtocolError, match="too short"):
            nfc_open._parse_open_reply(bytes(40))


def _frame(msg_type: int, body: bytes = b"") -> bytes:
    return (struct.pack("<I", msg_type) + body).ljust(nfc_open.NFC_MSG_SIZE, b"\x00")


def _session_params_reply(version_flag: int) -> bytes:
    body = bytearray(16)
    body[nfc_open.NFC_SESSION_VERSION_FLAG] = version_flag
    return _frame(nfc_open.NFC_MSG_SESSION_PARAMS_REPLY, bytes(body))


def _sent_messages(sent: list[bytes]) -> list[int | bytes]:
    messages: list[int | bytes] = []
    for blob in sent:
        if len(blob) == nfc_open.NFC_MSG_SIZE:
            messages.append(struct.unpack_from("<I", blob)[0])
        else:
            messages.append(blob)
    return messages


class TestHandshakeByEsxiVersion:
    """Library version selects PlainText only. The wire version selects the rest."""

    @pytest.mark.parametrize(
        ("library_version", "wire_version", "expected"),
        [
            (
                11,
                11,
                [
                    nfc_open.NFC_MSG_HANDSHAKE,
                    nfc_open.NFC_MSG_SESSION_PARAMS,
                    nfc_open.NFC_MSG_VERSION,
                    nfc_open.NFC_MSG_CONNECTION_DATA,
                    b"vddk",
                    b"nbdmode",
                    nfc_open.NFC_MSG_SESSION_FEATURES,
                    nfc_open.NFC_MSG_AIO_SESSION_OPEN,
                ],
            ),
            (
                None,
                11,
                [
                    nfc_open.NFC_MSG_HANDSHAKE,
                    nfc_open.NFC_MSG_SESSION_PARAMS,
                    nfc_open.NFC_MSG_VERSION,
                    nfc_open.NFC_MSG_CONNECTION_DATA,
                    b"vddk",
                    b"nbdmode",
                    nfc_open.NFC_MSG_SESSION_FEATURES,
                    nfc_open.NFC_MSG_AIO_SESSION_OPEN,
                ],
            ),
            (
                7,
                7,
                [
                    nfc_open.NFC_MSG_SESSION_PARAMS,
                    nfc_open.NFC_MSG_VERSION,
                    nfc_open.NFC_MSG_CONNECTION_DATA,
                    b"vddk",
                    b"nbdmode",
                    nfc_open.NFC_MSG_SESSION_FEATURES,
                    nfc_open.NFC_MSG_AIO_SESSION_OPEN,
                ],
            ),
            (
                2,
                2,
                [
                    nfc_open.NFC_MSG_SESSION_PARAMS,
                    nfc_open.NFC_MSG_VERSION,
                    nfc_open.NFC_MSG_AIO_SESSION_OPEN,
                ],
            ),
            (
                0,
                2,
                [
                    nfc_open.NFC_MSG_SESSION_PARAMS,
                    nfc_open.NFC_MSG_VERSION,
                    nfc_open.NFC_MSG_AIO_SESSION_OPEN,
                ],
            ),
            (
                0,
                0,
                [
                    nfc_open.NFC_MSG_SESSION_PARAMS,
                    nfc_open.NFC_MSG_VERSION,
                    nfc_open.NFC_MSG_AIO_SESSION_OPEN,
                ],
            ),
        ],
    )
    def test_classic_messages_follow_the_host(
        self,
        library_version: int | None,
        wire_version: int,
        expected: list[int | bytes],
    ) -> None:
        """Each ESXi generation sends only the messages that generation accepts.

        11 and ``None`` are ESXi 8 (and an unknown query failure). 7 is
        ESXi 7. 2 is ESXi 6.7 asked directly. Library 0 with wire
        version 2 is ESXi 6.7 behind a vCenter that answered
        ``NotSupported``. Library 0 with wire version 0 is ESXi 6.5.
        """
        sock = _FakeSocket(
            replies=_session_params_reply(1)
            + _frame(nfc_open.NFC_MSG_VERSION, struct.pack("<I", wire_version))
            + _frame(nfc_open.NFC_MSG_AIO_SESSION_OPEN)
        )
        negotiated = nfc_open._handshake(
            sock, "vddk", "nbdmode", nfc_open.NFC_PROTOCOL_VERSION, library_version
        )
        assert negotiated == wire_version
        assert _sent_messages(sock.sent) == expected

    def test_esxi_6_0_skips_plaintext_and_uses_fssrvr(self) -> None:
        """ESXi 6.0 clears the version flag and never opens an AIO session."""
        sock = _FakeSocket(replies=_session_params_reply(0))
        negotiated = nfc_open._handshake(
            sock, "vddk", "nbdmode", nfc_open.NFC_PROTOCOL_VERSION, 0
        )
        assert negotiated == nfc_open.NFC_FSSRVR_VERSION
        assert _sent_messages(sock.sent) == [nfc_open.NFC_MSG_SESSION_PARAMS]

    def test_plaintext_session_complete_names_the_rejected_handshake(self) -> None:
        """A type-4 reply after PlainText is the pre-8 close, not a 902 failure."""
        sock = _FakeSocket(replies=_frame(nfc_open.NFC_MSG_SESSION_COMPLETE))
        with pytest.raises(nfc_open.NfcProtocolError, match="PlainText"):
            nfc_open._handshake(
                sock, "vddk", "nbdmode", nfc_open.NFC_PROTOCOL_VERSION, 11
            )


class TestAioPrepareByVersion:
    def test_res_pool_starts_at_esxi_7(self) -> None:
        """ESXi 6.5 and 6.7 are not sent SET_RES_POOL. ESXi 7 and 8 are."""
        disk = mock.Mock()
        disk.aio_buffer_size = nfc_open.NFC_AIO_BUFFER_SIZE
        disk.aio_buffer_count = nfc_open.NFC_AIO_BUFFER_COUNT
        disk.nfc_version = 2
        nfc_open._aio_prepare(disk)
        older = [call.args[0] for call in disk._aio_roundtrip.call_args_list]
        assert nfc_open.NFC_AIO_MSG_SET_RES_POOL not in older

        disk._aio_roundtrip.reset_mock()
        disk.nfc_version = 7
        nfc_open._aio_prepare(disk)
        newer = [call.args[0] for call in disk._aio_roundtrip.call_args_list]
        assert newer == [
            nfc_open.NFC_AIO_MSG_OPEN_SESSION,
            nfc_open.NFC_AIO_MSG_SET_SOCK_OPTS,
            nfc_open.NFC_AIO_MSG_SET_RES_POOL,
        ]
