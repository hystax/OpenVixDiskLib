# Copyright 2026 Cloudbase Solutions Srl
# All Rights Reserved.

"""Unit tests for the CBT helpers in ``nfc_auth``."""

from unittest import mock

import pytest
from pyVmomi import vim, vmodl

from openvixdisklib import nfc_auth


def _virtual_disk(key: int, change_id: str | None = None) -> vim.vm.device.VirtualDisk:
    disk = vim.vm.device.VirtualDisk()
    disk.key = key
    backing = vim.vm.device.VirtualDisk.FlatVer2BackingInfo()
    if change_id is not None:
        backing.changeId = change_id
    disk.backing = backing
    return disk


def _fake_vm(devices: list) -> mock.Mock:
    vm = mock.Mock(_moId="vm-1")
    vm.config.hardware.device = devices
    return vm


class TestDiskChangeId:
    def test_returns_change_id_for_matching_device(self) -> None:
        """The changeId on the matching VirtualDisk's backing is returned."""
        disk = _virtual_disk(key=2000, change_id="52 aa/1")
        vm = _fake_vm([disk])
        assert nfc_auth.disk_change_id(vm, 2000) == "52 aa/1"

    def test_no_matching_device_key_raises(self) -> None:
        """A device key not present on the VM raises ValueError."""
        vm = _fake_vm([_virtual_disk(key=2000, change_id="52 aa/1")])
        with pytest.raises(ValueError, match="no VirtualDisk with device key 9999"):
            nfc_auth.disk_change_id(vm, 9999)

    def test_empty_change_id_raises(self) -> None:
        """A matching disk with no changeId yet (CBT not active) raises."""
        vm = _fake_vm([_virtual_disk(key=2000, change_id=None)])
        with pytest.raises(ValueError, match="has no changeId yet"):
            nfc_auth.disk_change_id(vm, 2000)


class TestQueryChangedDiskAreas:
    def test_converts_result_to_dataclasses(self) -> None:
        """QueryChangedDiskAreas's result is converted to plain dataclasses."""
        vm = mock.Mock()
        vm.QueryChangedDiskAreas.return_value = mock.Mock(
            startOffset=0,
            length=10737418240,
            changedArea=[
                mock.Mock(start=0, length=65536),
                mock.Mock(start=2555904, length=65536),
            ],
        )
        snapshot = mock.Mock()

        result = nfc_auth.query_changed_disk_areas(vm, snapshot, 2000, "52 aa/1")

        vm.QueryChangedDiskAreas.assert_called_once_with(
            snapshot=snapshot, deviceKey=2000, startOffset=0, changeId="52 aa/1"
        )
        assert result == nfc_auth.ChangedDiskAreas(
            start_offset=0,
            length=10737418240,
            changed_areas=(
                nfc_auth.ChangedExtent(start=0, length=65536),
                nfc_auth.ChangedExtent(start=2555904, length=65536),
            ),
        )

    def test_passes_through_start_offset_and_wildcard_change_id(self) -> None:
        """A non-zero start_offset and change_id='*' are passed through as-is."""
        vm = mock.Mock()
        vm.QueryChangedDiskAreas.return_value = mock.Mock(
            startOffset=1024, length=0, changedArea=[]
        )
        snapshot = mock.Mock()

        result = nfc_auth.query_changed_disk_areas(
            vm, snapshot, 2000, "*", start_offset=1024
        )

        vm.QueryChangedDiskAreas.assert_called_once_with(
            snapshot=snapshot, deviceKey=2000, startOffset=1024, changeId="*"
        )
        assert result.changed_areas == ()


class TestServerNfcLibVersion:
    def test_reported_versions_pass_through(self) -> None:
        """ESXi 8, 7, 6.7, and 6.5 answers are returned unchanged."""
        si = mock.Mock()
        host = mock.Mock()
        with mock.patch.object(nfc_auth, "nfc_service") as nfc:
            for reported in (11, 7, 2, 0):
                nfc.return_value.GetServerNfcLibVersion.return_value = reported
                assert nfc_auth.server_nfc_lib_version(si, host) == reported

    def test_not_supported_skips_plaintext_without_forcing_fssrvr(self) -> None:
        """vCenter NotSupported is version 0, the same skip used for ESXi 6.5.

        The caller still reads the session-params flag, so an ESXi 6.7
        host behind that fault stays on AIO.
        """
        si = mock.Mock()
        host = mock.Mock()
        with mock.patch.object(nfc_auth, "nfc_service") as nfc:
            nfc.return_value.GetServerNfcLibVersion.side_effect = (
                vmodl.fault.NotSupported()
            )
            assert nfc_auth.server_nfc_lib_version(si, host) == 0

    def test_missing_method_is_version_0_and_other_failures_stay_unknown(self) -> None:
        """ESXi 6.0 has no method. Any other fault keeps the ESXi 8 handshake."""
        si = mock.Mock()
        host = mock.Mock()
        missing = vmodl.fault.InvalidRequest()
        missing.msg = "unknown type: NfcGetServerNfcLibVersion"
        other = vmodl.fault.InvalidRequest()
        other.msg = "A specified parameter was not correct: hostForAccess"
        with mock.patch.object(nfc_auth, "nfc_service") as nfc:
            nfc.return_value.GetServerNfcLibVersion.side_effect = missing
            assert nfc_auth.server_nfc_lib_version(si, host) == 0
            nfc.return_value.GetServerNfcLibVersion.side_effect = other
            assert nfc_auth.server_nfc_lib_version(si, host) is None
            nfc.return_value.GetServerNfcLibVersion.side_effect = RuntimeError("down")
            assert nfc_auth.server_nfc_lib_version(si, host) is None
