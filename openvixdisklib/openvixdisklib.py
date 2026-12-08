# Copyright 2026 Cloudbase Solutions Srl
# All Rights Reserved.

"""Drop-in replacement for ``tests.integration.vixdisklib`` that does not
use VDDK.

Callers can switch with::

    from openvixdisklib import openvixdisklib as vixdisklib

``VixDiskLibHandle.connect`` / ``open`` / ``read`` match the VDDK wrapper
in ``tests/integration/vixdisklib.py``. VIM login uses pyVmomi; NFC ticket,
authd, and disk I/O use ``nfc_auth`` and ``nfc_open``. Linux HotAdd uses
``hotadd``.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import threading
from collections.abc import Iterator

from pyVim.connect import Disconnect
from pyVmomi import vim

from openvixdisklib import hotadd, nfc_auth, nfc_open

ReadResult = nfc_open.ReadResult
# VDDK's VcSdkClient ConnKeepAliveTimer period. The SOAP stub pings
# more often; this is the timer on the ConnectEx session itself.
VIM_KEEPALIVE_S = 60.0
ReadFragment = nfc_open.ReadFragment
DiskInfo = nfc_open.DiskInfo
DiskGeometry = nfc_open.DiskGeometry
AllocatedBlock = nfc_open.AllocatedBlock

LOG = logging.getLogger(__name__)

VIXDISKLIB_VERSION_MAJOR = 8
VIXDISKLIB_VERSION_MINOR = 0

VIXDISKLIB_SECTOR_SIZE = 512

VIXDISKLIB_CRED_UID = 1

VIXDISKLIB_FLAG_OPEN_UNBUFFERED = 1
VIXDISKLIB_FLAG_OPEN_SINGLE_LINK = 2
VIXDISKLIB_FLAG_OPEN_READ_ONLY = 4

VIXDISKLIB_FLAG_OPEN_COMPRESSION_ZLIB = 16
VIXDISKLIB_FLAG_OPEN_COMPRESSION_FASTLZ = 32
VIXDISKLIB_FLAG_OPEN_COMPRESSION_SKIPZ = 64


def _nfc_compression(flags: int) -> int:
    """Return the NFC IO compression type for VixDiskLib open ``flags``."""
    alg = flags & (
        VIXDISKLIB_FLAG_OPEN_COMPRESSION_ZLIB
        | VIXDISKLIB_FLAG_OPEN_COMPRESSION_FASTLZ
        | VIXDISKLIB_FLAG_OPEN_COMPRESSION_SKIPZ
    )
    if alg == 0:
        return nfc_open.NFC_COMPRESSION_NONE
    if alg == VIXDISKLIB_FLAG_OPEN_COMPRESSION_ZLIB:
        return nfc_open.NFC_COMPRESSION_ZLIB
    if alg == VIXDISKLIB_FLAG_OPEN_COMPRESSION_FASTLZ:
        return nfc_open.NFC_COMPRESSION_FASTLZ
    if alg == VIXDISKLIB_FLAG_OPEN_COMPRESSION_SKIPZ:
        return nfc_open.NFC_COMPRESSION_SKIPZ
    if alg & (alg - 1):
        raise NotImplementedError(
            "Cannot set two or more NBD compression algorithms at the same time"
        )
    raise NotImplementedError(f"NBD compression open flag 0x{alg:x} is not supported")


VIX_SUPPORTED_COMPATIBILITY_MODES = ["8.0"]


def get_buffer(size: int):
    """Return a ctypes buffer of ``size`` bytes, as the VDDK wrapper did."""
    return ctypes.create_string_buffer(size)


def _parse_vm_moref(vmx_spec: str | None) -> str:
    if not vmx_spec:
        raise ValueError("vmx_spec is required (for example 'moref=vm-13098')")
    if "=" in vmx_spec:
        kind, value = vmx_spec.split("=", 1)
        if kind.lower() != "moref" or not value:
            raise ValueError(f"unsupported vmx_spec: {vmx_spec}")
        return value
    return vmx_spec


def _available_transports() -> list[str]:
    """Return transports this process can use, in advertisement order."""
    modes = ["nbdssl", "nbd"]
    if hotadd.is_vmware_guest():
        modes.append("hotadd")
    return modes


def _select_transport(transport_modes: str | None) -> str:
    """Return the first requested transport this replacement can use.

    ``None`` defaults to ``nbdssl``. A colon-separated list (VDDK
    style, for example ``file:san:hotadd:nbdssl:nbd``) picks the first
    of ``nbdssl``, ``nbd``, and ``hotadd`` that is usable here.
    ``hotadd`` is usable only inside a VMware guest.
    """
    if transport_modes is None:
        return "nbdssl"
    usable = set(_available_transports())
    for mode in transport_modes.split(":"):
        if mode in usable:
            return mode
    raise NotImplementedError(
        f"supported transports are {' and '.join(_available_transports())}, "
        f"got {transport_modes!r}"
    )


class _VimSessionKeepAlive:
    """Ping a ConnectEx VIM session while disk I/O is in progress.

    NBD, NBDSSL, and HotAdd all leave this SOAP session idle during the
    copy. VDDK's ``ConnKeepAliveTimer`` covers those transports from the
    login, not from one disk. ``lock`` is the connection's VIM lock so
    ``CurrentTime`` does not overlap a ticket or a HotAdd reconfigure.
    """

    def __init__(self, si: vim.ServiceInstance, lock: threading.RLock) -> None:
        self._si = si
        self._lock = lock
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="openvixdisklib-vim-keepalive",
            daemon=True,
        )

    def start(self) -> None:
        """Start the ping thread."""
        self._thread.start()

    def stop(self) -> None:
        """Stop the ping thread and wait until it has left ``CurrentTime``.

        Safe when ``start`` never ran, when the ping already stopped
        itself after a failed call, and when ``stop`` runs again.
        """
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=60)
            if self._thread.is_alive():
                LOG.warning(
                    "VIM session keepalive was still inside CurrentTime at logout"
                )

    def _run(self) -> None:
        while not self._stop.is_set():
            if self._stop.wait(VIM_KEEPALIVE_S):
                return
            # Timed acquire so a detach that holds the lock cannot pin
            # this thread across logout. ``stop`` only joins; it does
            # not take the lock.
            if not self._lock.acquire(timeout=1):
                continue
            try:
                if self._stop.is_set():
                    return
                try:
                    self._si.CurrentTime()
                except Exception as exc:
                    LOG.warning("VIM session keepalive failed; stopping: %s", exc)
                    self._stop.set()
                    return
            finally:
                self._lock.release()


class _Connection:
    """VIM session plus the VM moref needed to issue an NFC ticket at Open."""

    def __init__(
        self,
        si: vim.ServiceInstance,
        vm_moref: str,
        snapshot_ref: str | None,
        thumbprint: str | None,
        allow_untrusted: bool,
        read_only: bool,
        transport_mode: str,
    ) -> None:
        self.si = si
        self.vm_moref = vm_moref
        self.snapshot_ref = snapshot_ref
        self.thumbprint = thumbprint
        self.allow_untrusted = allow_untrusted
        self.read_only = read_only
        self.transport_mode = transport_mode
        self._vim_lock = threading.RLock()
        self._keepalive = _VimSessionKeepAlive(si, self._vim_lock)


class _DiskHandle:
    """Opened disk (NFC or HotAdd) plus an optional authd TLS socket."""

    def __init__(
        self,
        disk: nfc_open.NfcDisk | nfc_open.FssrvrDisk | hotadd.HotAddDisk,
        transport_mode: str,
        vim_lock: threading.RLock,
        authd_sock=None,
    ) -> None:
        self.disk = disk
        self.authd_sock = authd_sock
        self.transport_mode = transport_mode
        self._vim_lock = vim_lock


class VixDiskLibHandle:
    """VDDK-compatible handle backed by pyVmomi and the NFC replacement."""

    def __init__(
        self,
        config_path: str | None = None,
        vixdisklib_compatibility_version: str | None = None,
    ) -> None:
        """Accept the VDDK wrapper constructor; no native library is loaded.

        Args:
            config_path: Ignored. VDDK used this for logging plugins.
            vixdisklib_compatibility_version: Optional ``major.minor`` string
                such as ``8.0``. Must be in
                ``VIX_SUPPORTED_COMPATIBILITY_MODES``.
        """
        del config_path
        target_versions = VIX_SUPPORTED_COMPATIBILITY_MODES
        if vixdisklib_compatibility_version:
            if (
                vixdisklib_compatibility_version
                not in VIX_SUPPORTED_COMPATIBILITY_MODES
            ):
                raise ValueError(
                    "Unsupported vixDiskLib compatibility version '%s'. "
                    "Supported versions: %s"
                    % (
                        vixdisklib_compatibility_version,
                        VIX_SUPPORTED_COMPATIBILITY_MODES,
                    )
                )
            target_versions = [vixdisklib_compatibility_version]
        LOG.debug("vixDiskLib versions targeted: %s", target_versions)
        version_used = target_versions[-1]
        LOG.info(
            "Successfully initialized vixDiskLib with target version '%s'", version_used
        )

    @classmethod
    def get_vix_disklib_name(cls) -> str:
        """Return the native library name; this replacement does not load it."""
        if os.name == "nt":
            return "vixDiskLib.dll"
        return "libvixDiskLib.so"

    def get_transport_modes(self) -> list[str]:
        """Return the transport modes this process can use."""
        return _available_transports()

    def get_transport_mode(self, disk_handle: _DiskHandle) -> str:
        """Return the transport used for ``disk_handle``."""
        return disk_handle.transport_mode

    @contextlib.contextmanager
    def connect(
        self,
        server_name: str,
        thumbprint: str | None,
        username: str,
        password: str,
        vmx_spec: str | None = None,
        snapshot_ref: str | None = None,
        read_only: bool = True,
        transport_modes: str | None = None,
        port: int = 443,
        allow_untrusted: bool = False,
    ) -> Iterator[_Connection]:
        """Login to vCenter/ESXi. Matches ``VixDiskLib_ConnectEx``.

        The NFC ticket and authd handshake are deferred to ``open``, as in
        VDDK. Writable opens use ``NfcRandomAccessOpenDisk``; read-only
        opens use ``NfcGetVmFiles``. ``snapshot_ref`` is accepted for API
        compatibility and is not sent on the ticket SOAP call. A
        ``CurrentTime`` ping every 60 seconds keeps this VIM session
        alive for NBD, NBDSSL, and HotAdd, matching VDDK's
        ``ConnKeepAliveTimer``.

        Args:
            server_name: vCenter or ESXi hostname/IP.
            thumbprint: SHA-1 thumbprint of the management TLS certificate.
                When set, the certificate is pinned and need not be in
                the system CA store.
            username: VIM user name.
            password: VIM password.
            vmx_spec: VM selector, ``moref=vm-…``.
            snapshot_ref: Snapshot moref. Unused on the NFC ticket.
                Required for HotAdd when the source VM is powered on.
            read_only: When False, the disk may be opened for write.
            transport_modes: ``nbdssl``, ``nbd``, ``hotadd``, or a colon
                list. The first usable mode is used; ``None`` defaults
                to ``nbdssl``. ``hotadd`` is usable only in a VMware
                guest.
            port: HTTPS port, usually 443.
            allow_untrusted: Skip management TLS verification when True.
                When False with no ``thumbprint``, the system CA store
                is used.
        """
        LOG.debug(
            "Connecting VixDiskLib: server_name=%s thumbprint=%s "
            "vmx_spec=%s snapshot_ref=%s read_only=%s transport_modes=%s "
            "port=%s allow_untrusted=%s",
            server_name,
            thumbprint,
            vmx_spec,
            snapshot_ref,
            read_only,
            transport_modes,
            port,
            allow_untrusted,
        )
        transport_mode = _select_transport(transport_modes)
        vm_moref = _parse_vm_moref(vmx_spec)
        si = nfc_auth.connect_vim(
            server_name,
            username,
            password,
            port=port,
            thumbprint=thumbprint,
            allow_untrusted=allow_untrusted,
        )
        conn = _Connection(
            si,
            vm_moref,
            snapshot_ref,
            thumbprint,
            allow_untrusted,
            read_only,
            transport_mode,
        )
        try:
            conn._keepalive.start()
            yield conn
        finally:
            self.disconnect(conn)

    @contextlib.contextmanager
    def open(
        self,
        conn: _Connection,
        disk_path: str,
        flags: int = VIXDISKLIB_FLAG_OPEN_READ_ONLY,
        aio_buffer_size: int = nfc_open.NFC_AIO_BUFFER_SIZE,
        aio_buffer_count: int = nfc_open.NFC_AIO_BUFFER_COUNT,
        nfc_version: int | None = None,
    ) -> Iterator[_DiskHandle]:
        """Open ``disk_path`` over NFC or HotAdd. Matches ``VixDiskLib_Open``.

        Read-only NFC opens request ``NfcGetVmFiles`` (VM only). The
        VMDK path, including a snapshot parent such as ``…-000007.vmdk``,
        is sent on NFC ``OPEN_FILE``. Writable NFC opens use
        ``NfcRandomAccessOpenDisk`` and resolve a device key from the
        disk's backing chain. ``hotadd`` SCSI-attaches the VMDK to this
        guest (Linux proxy) and opens the local block device.

        Args:
            conn: Connection from ``connect``.
            disk_path: Datastore path of the VMDK.
            flags: Open flags. ``VIXDISKLIB_FLAG_OPEN_READ_ONLY`` opens
                the disk read-only; omit it for write.
                ``VIXDISKLIB_FLAG_OPEN_COMPRESSION_ZLIB``,
                ``_FASTLZ``, and ``_SKIPZ`` each compress NFC IO with
                their respective algorithm; at most one may be set.
                Compression flags are not supported with ``hotadd``.
            aio_buffer_size: NFC AIO extra size in bytes, advertised in
                OPEN_SESSION. Default 64 KiB. ESXi 8 accepts 2 MiB
                (``2097152``) and rejects 16 MiB and 32 MiB. This is an
                OpenVixDiskLib extension (VDDK uses
                ``vixDiskLib.nfcAio.Session.BufSizeIn64KB``). Ignored
                for HotAdd.
            aio_buffer_count: NFC AIO buffer pool count. Default 1.
                VDDK's default is 4. Ignored for HotAdd.
            nfc_version: NFC protocol version advertised to the host.
                ``None`` uses ``NFC_PROTOCOL_VERSION`` (11). The host
                replies with the version it will use. ESXi 6.0 does not
                answer that message and is opened with fssrvr I/O.
        """
        LOG.debug("Openning VixDiskLib disk: %s", disk_path)
        compression = _nfc_compression(flags)
        read_only = bool(flags & VIXDISKLIB_FLAG_OPEN_READ_ONLY)
        if not read_only and conn.read_only:
            raise NotImplementedError("ConnectEx was read-only; cannot open for write")

        vm = vim.VirtualMachine(conn.vm_moref, conn.si._stub)
        if conn.transport_mode == "hotadd":
            if compression != nfc_open.NFC_COMPRESSION_NONE:
                raise NotImplementedError(
                    "NBD compression open flags are not supported with hotadd"
                )
            with conn._vim_lock:
                disk = hotadd.open_disk(
                    conn.si,
                    vm,
                    disk_path,
                    snapshot_ref=conn.snapshot_ref,
                    read_only=read_only,
                )
            handle = _DiskHandle(disk, conn.transport_mode, conn._vim_lock)
            try:
                yield handle
            finally:
                self.close(handle)
            return

        nfc_ssl = conn.transport_mode == "nbdssl"
        fallback_host = conn.si._stub.host.rsplit(":", 1)[0]
        with conn._vim_lock:
            ticket = nfc_auth.get_nfc_ticket(
                conn.si,
                vm,
                read_only=read_only,
                disk_path=None if read_only else disk_path,
            )
            server_nfc_version = nfc_auth.server_nfc_lib_version(
                conn.si, vm.runtime.host
            )
        authd_sock = nfc_auth.connect_authd(
            ticket,
            allow_untrusted=conn.allow_untrusted,
            nfc_ssl=nfc_ssl,
            fallback_host=fallback_host,
        )
        session = nfc_auth.NfcAuthSession(conn.si, ticket, authd_sock, nfc_ssl=nfc_ssl)
        try:
            nfc_disk = nfc_open.open_disk(
                session,
                disk_path,
                read_only=read_only,
                compression=compression,
                aio_buffer_size=aio_buffer_size,
                aio_buffer_count=aio_buffer_count,
                version=(
                    nfc_version
                    if nfc_version is not None
                    else nfc_open.NFC_PROTOCOL_VERSION
                ),
                server_nfc_version=server_nfc_version,
                server_hostname=ticket.host or fallback_host,
            )
        except Exception:
            authd_sock.close()
            raise
        handle = _DiskHandle(
            nfc_disk, conn.transport_mode, conn._vim_lock, authd_sock
        )
        try:
            yield handle
        finally:
            self.close(handle)

    def get_info(self, disk_handle: _DiskHandle) -> nfc_open.DiskInfo:
        """Return disk info. Matches ``VixDiskLib_GetInfo``.

        ``capacity_sectors``/``phys_geo`` are free (already in the
        ``OPEN_FILE`` reply from ``open()``); ``bios_geo``/
        ``adapter_type``/``uuid`` cost 5 ``DDB_GET`` round trips, same
        as real VDDK pays on every ``GetInfo`` call. See
        ``docs/nfc_open.md``. HotAdd has no DDB channel; capacity comes
        from the guest block device.
        """
        if disk_handle.transport_mode == "hotadd":
            info = disk_handle.disk.info
            if info is None:
                raise NotImplementedError("HotAdd disk has no capacity info")
            return info
        return disk_handle.disk.query_full_info()

    def query_allocated_blocks(
        self,
        disk_handle: _DiskHandle,
        start_sector: int,
        num_sectors: int,
        chunk_size_sectors: int = nfc_open.NFC_QUERY_ALLOCATED_BLOCKS_CHUNK_SECTORS,
    ) -> tuple[nfc_open.AllocatedBlock, ...]:
        """Return allocated runs. Matches ``VixDiskLib_QueryAllocatedBlocks``.

        Args:
            disk_handle: Handle from ``open()``.
            start_sector: Sector offset from the start of the disk.
            num_sectors: Number of sectors to query; must be a multiple
                of ``chunk_size_sectors``.
            chunk_size_sectors: Minimum run granularity, in sectors.
        """
        if disk_handle.transport_mode == "hotadd":
            raise NotImplementedError(
                "QueryAllocatedBlocks is not supported with hotadd"
            )
        return disk_handle.disk.query_allocated_blocks(
            start_sector, num_sectors, chunk_size_sectors
        )

    def read(
        self,
        disk_handle: _DiskHandle,
        start_sector: int,
        num_sectors: int,
        buf: ctypes.Array | bytearray | memoryview,
        skip_decompression: bool = False,
    ) -> ReadResult:
        """Read ``num_sectors`` from ``start_sector`` into ``buf``.

        Args:
            disk_handle: Handle from ``open``.
            start_sector: First sector to read.
            num_sectors: Number of sectors to read.
            buf: Destination buffer (``get_buffer`` or a writable bytes-like).
                Uncompressed NFC extra is received into this buffer
                unless ``skip_decompression`` is True.
            skip_decompression: OpenVixDiskLib extension. When True,
                pack NFC extras densely from offset 0 without FastLZ
                decompress. ``ReadResult.fragments`` lists each extra
                (``ReadFragment``). ``ReadFragment.dest`` is the byte
                offset inside this uncompressed read, not a disk
                offset. Completion still uses uncompressed
                lengths. With no FASTLZ open flag this only records
                raw extras (``compressed_length == uncompressed_length``).

        Returns:
            Uncompressed and wire lengths. ``fragments`` is empty unless
            ``skip_decompression`` is True.
        """
        return disk_handle.disk.readinto(
            start_sector,
            num_sectors,
            memoryview(buf),
            skip_decompression=skip_decompression,
        )

    def write(
        self,
        disk_handle: _DiskHandle,
        start_sector: int,
        num_sectors: int,
        buf: ctypes.Array | bytes | bytearray | memoryview,
    ) -> None:
        """Write ``num_sectors`` from ``buf`` starting at ``start_sector``.

        Args:
            disk_handle: Handle from ``open``.
            start_sector: First sector to write.
            num_sectors: Number of sectors to write.
            buf: Source buffer (``get_buffer`` or a bytes-like).
        """
        length = num_sectors * VIXDISKLIB_SECTOR_SIZE
        if isinstance(buf, (bytes, bytearray, memoryview)):
            data = bytes(buf[:length])
        else:
            data = buf.raw[:length]
        disk_handle.disk.write(start_sector, num_sectors, data)

    def close(self, disk_handle: _DiskHandle) -> None:
        """Close the VMDK and, for NFC, the authd socket.

        Args:
            disk_handle: Handle from ``open``.
        """
        LOG.debug("Closing VixDiskLib disk handle: %s", disk_handle)
        try:
            # HotAdd detach is another SOAP call on this session. NBD
            # close only shuts the NFC socket; the lock is still held
            # so a keepalive ping cannot overlap the detach.
            with disk_handle._vim_lock:
                disk_handle.disk.close()
        finally:
            if disk_handle.authd_sock is not None:
                try:
                    disk_handle.authd_sock.close()
                except OSError:
                    pass

    def disconnect(self, conn: _Connection) -> None:
        """Logout of the VIM session.

        Args:
            conn: Connection from ``connect``.
        """
        LOG.debug("Disconnecting VixDiskLib")
        try:
            conn._keepalive.stop()
        finally:
            Disconnect(conn.si)

    def exit(self) -> None:
        """No-op; there is no native VDDK library to tear down."""
        return
