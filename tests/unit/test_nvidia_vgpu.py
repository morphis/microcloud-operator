# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Test NVIDIA host provisioning with fake sysfs and NVIDIA command output."""

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import ops
import ops.testing as testing
import pytest

import nvidia_vgpu as host
import nvidia_vgpu_setup as setup
from problems import Transient
from tests.unit.test_charm import _charm_stub

PF = "0000:41:00.0"
PCI = "00000000:41:00.0"
PROFILE_TABLE = "|   0  MIG 1g.24gb   19   4/4   23.00   No |\n"
GI_TABLE = "|   0  MIG 1g.24gb   19   3     0:1 |\n"
QUERY = ("nvidia-smi", "--query-gpu=index,pci.bus_id,mig.mode.current", "--format=csv,noheader")
MIG = ("nvidia-smi", "mig", "-i", PF)


@pytest.fixture
def kernel(tmp_path, monkeypatch):
    for name in (
        "STATE_FILE",
        "DESIRED_FILE",
        "SETUP_SCRIPT",
        "UNIT_FILE",
        "KVM",
        "CPUINFO",
        "MODULES",
        "IOMMU_GROUPS",
        "BOOT_ID",
        "GRUB_FILE",
        "NOUVEAU_FILE",
    ):
        monkeypatch.setattr(host, name, tmp_path / name.lower())
    for name in ("SRIOV_MANAGE", "PCI_DEVICES", "LOCK_FILE"):
        monkeypatch.setattr(setup, name, tmp_path / name.lower())
    host.CPUINFO.write_text("vendor_id\t: GenuineIntel\n")
    host.BOOT_ID.write_text("first-boot\n")
    host.MODULES.write_text("")
    host.KVM.touch()
    host.IOMMU_GROUPS.mkdir()
    setup.PCI_DEVICES.mkdir()


@pytest.fixture
def commands(monkeypatch):
    calls = []
    replies = {}

    def run(args, *, check, capture_output, text, timeout):
        calls.append(args)
        response = replies.get(args, "")
        if callable(response):
            response = response()
        if isinstance(response, tuple):
            code, stderr = response
            return subprocess.CompletedProcess(args, code, stdout="", stderr=stderr)
        return subprocess.CompletedProcess(args, 0, stdout=response, stderr="")

    monkeypatch.setattr(setup.subprocess, "run", run)
    return calls, replies


def vf(gpu, type_id="0", gi_id=None):
    gpu.path.mkdir(exist_ok=True)
    (gpu.path / "sriov_totalvfs").write_text("1")
    (gpu.path / "sriov_numvfs").write_text("1")
    path = gpu.path / "virtfn0" / "nvidia"
    path.mkdir(parents=True, exist_ok=True)
    (path / "current_vgpu_type").write_text(type_id)
    if gi_id is not None:
        (path / "gpu_instance_id").write_text(str(gi_id))
    return path


def test_reboot_loop_guard(kernel, commands, monkeypatch):
    monkeypatch.setattr(host.platform, "machine", lambda: "x86_64")
    calls, _ = commands
    problem = host.NvidiaVGPU(auto_reboot=True).ensure_prerequisites()
    assert isinstance(problem, Transient)
    assert calls == [("update-grub",), ("juju-reboot",)]
    assert "intel_iommu=on" in host.GRUB_FILE.read_text()
    state = json.loads(host.STATE_FILE.read_text())
    assert state == {
        "last_reboot_boot_id": "first-boot",
        "last_reboot_reason": "IOMMU enabled in GRUB",
    }

    assert isinstance(host.NvidiaVGPU(auto_reboot=True).ensure_prerequisites(), Transient)
    host.BOOT_ID.write_text("next-boot\n")
    problem = host.NvidiaVGPU(auto_reboot=True).ensure_prerequisites()
    assert type(problem) is str
    assert "persisted after reboot" in problem
    assert calls == [("update-grub",), ("juju-reboot",)]


def test_arm64_empty_iommu_blocks(kernel, commands, monkeypatch):
    monkeypatch.setattr(host.platform, "machine", lambda: "aarch64")
    assert (
        "Enable SMMU/IOMMU in firmware" in host.NvidiaVGPU(auto_reboot=True).ensure_prerequisites()
    )
    assert commands[0] == []


def test_nouveau_reboot_manual(kernel, commands):
    (host.IOMMU_GROUPS / "1").mkdir()
    host.MODULES.write_text("nouveau 1234 0 - Live 0x0\n")
    problem = host.NvidiaVGPU(auto_reboot=False).ensure_prerequisites()
    assert type(problem) is str
    assert "Reboot host" in problem
    assert host.NOUVEAU_FILE.read_text() == "blacklist nouveau\noptions nouveau modeset=0\n"
    assert commands[0] == [("update-initramfs", "-u")]


def test_driver_install_checksum_and_vendor_module(kernel, commands, tmp_path, monkeypatch):
    calls, replies = commands
    package = tmp_path / "vgpu.deb"
    package.write_bytes(b"resource")
    monkeypatch.setattr(host.shutil, "which", lambda _: None)
    monkeypatch.setattr(host.platform, "release", lambda: "7.0.0-test")
    replies[("dpkg-deb", "-f", str(package), "Depends", "Pre-Depends")] = "Depends: dkms"
    setup.SRIOV_MANAGE.touch()
    setup.SRIOV_MANAGE.chmod(0o755)
    host.MODULES.write_text("nvidia 1234 0 - Live 0x0\n")
    assert "Reboot host" in host.NvidiaVGPU(auto_reboot=False).ensure_driver_installed(package)
    assert calls[-2:] == [
        ("apt-get", "install", "-y", "linux-headers-7.0.0-test", "dkms"),
        ("apt-get", "install", "-y", str(package)),
    ]

    host.BOOT_ID.write_text("next-boot\n")
    calls.clear()
    assert "Reboot host" in host.NvidiaVGPU(auto_reboot=False).ensure_driver_installed(package)
    assert calls == []

    host.MODULES.write_text("nvidia_vgpu_vfio 1234 0 - Live 0x0\n")
    replies[("systemctl", "is-enabled", host.MANAGER)] = "enabled\n"
    replies[("systemctl", "is-active", host.MANAGER)] = "activating\n"
    assert isinstance(
        host.NvidiaVGPU(auto_reboot=False).ensure_driver_installed(package), Transient
    )

    replies[("systemctl", "is-active", host.MANAGER)] = "active\n"
    assert host.NvidiaVGPU(auto_reboot=False).ensure_driver_installed(package) is None
    assert calls[-1] == ("nvidia-smi",)
    assert not any(args[0] == "apt-get" for args in calls)


@pytest.mark.parametrize("config", ["[]", '{"*":["1g.24gb,19"]}', '{"*":[true]}', '{"oops": []}'])
def test_invalid_config(config):
    with pytest.raises(setup.GPUError, match="nvidia-mig-config"):
        setup.parse_mig_config(config)


def test_selectors_normalize_and_override_wildcard(kernel, commands):
    _, replies = commands
    replies[QUERY] = f"0, {PCI}, Enabled\n1, 00000000:81:00.0, [N/A]\n"
    gpus = setup.discover()
    profiles = setup.parse_mig_config('{"*":[19], "00000000:41:00.0":["MIG 1g.24gb"]}')
    assert setup.select_layout(gpus, profiles) == {PF: ["1g.24gb"], "0000:81:00.0": None}


def test_disable_vfs_before_enabling_mig(kernel, commands):
    gpu = setup.GPU("0", PF, "Disabled")
    vf(gpu)
    calls, replies = commands
    replies[("nvidia-smi", "-i", PF, "--query-gpu=mig.mode.current", "--format=csv,noheader")] = (
        "Enabled"
    )
    replies[(*MIG, "-lgip")] = PROFILE_TABLE
    replies[(*MIG, "-dci")] = (1, "No compute instances found")
    replies[(*MIG, "-dgi")] = (1, "No GPU instances found")

    setup.ensure_mig(gpu, ["1g.24gb"], force=False)

    assert calls.index((str(setup.SRIOV_MANAGE), "-d", PF)) < calls.index(
        ("nvidia-smi", "-i", PF, "-mig", "1")
    )
    assert calls[-3:] == [(*MIG, "-dci"), (*MIG, "-dgi"), (*MIG, "-cgi", "19")]


def test_clear_config_disables_mig(kernel, commands):
    gpu = setup.GPU("0", PF, "Enabled")
    vf(gpu)
    calls, replies = commands
    replies[("nvidia-smi", "-i", PF, "--query-gpu=mig.mode.current", "--format=csv,noheader")] = (
        "Disabled"
    )
    layout = setup.select_layout([gpu], setup.parse_mig_config(""))
    setup.ensure_mig(gpu, layout[PF], force=False)
    assert calls[:4] == [
        (str(setup.SRIOV_MANAGE), "-d", PF),
        (*MIG, "-dci"),
        (*MIG, "-dgi"),
        ("nvidia-smi", "-i", PF, "-mig", "0"),
    ]


def test_validate_active_vgpu_layout_change_and_profile_idempotency(kernel, commands):
    gpu = setup.GPU("0", PF, "Enabled")
    vf(gpu, "560")
    calls, replies = commands
    replies[(*MIG, "-lgip")] = PROFILE_TABLE
    replies[(*MIG, "-lgi")] = GI_TABLE

    setup.ensure_mig(gpu, ["1g.24gb"], force=False)
    assert calls == [(*MIG, "-lgip"), (*MIG, "-lgi")]
    with pytest.raises(setup.GPUError, match="blocked by active vGPUs"):
        setup.ensure_mig(gpu, ["19", "19"], force=False)
    with pytest.raises(setup.GPUError, match="Cannot disable MIG"):
        setup.ensure_mig(gpu, [], force=False)
    assert all(call[-1] in ("-lgip", "-lgi") for call in calls)
    setup.ensure_mig(gpu, ["19", "19"], force=True)
    assert calls[-1] == (*MIG, "-cgi", "19,19")


def test_sriov_enable_verifies_vendor_sysfs(kernel, commands):
    gpu = setup.GPU("0", PF, "Disabled")
    gpu.path.mkdir()
    (gpu.path / "sriov_totalvfs").write_text("1")
    (gpu.path / "sriov_numvfs").write_text("0")
    calls, replies = commands
    with pytest.raises(setup.GPUError, match="missing nvidia/current_vgpu_type"):
        setup.ensure_sriov_and_mode(gpu, False)
    assert calls == [(str(setup.SRIOV_MANAGE), "-e", PF)]

    def enable():
        vf(gpu)
        return ""

    replies[(str(setup.SRIOV_MANAGE), "-e", PF)] = enable
    setup.ensure_sriov_and_mode(gpu, False)
    assert calls[-1] == ("nvidia-smi", "-i", "0", "-q")


def test_mixed_mode_uses_gi_and_checks_only_affected_assignments(kernel, commands):
    gpu = setup.GPU("0", PF, "Enabled")
    vf(gpu, "560", gi_id=3)
    calls, replies = commands
    replies[("nvidia-smi", "-i", "0", "-q")] = "Heterogeneous Time-Slice Sizes : Supported"
    replies[(*MIG, "-lgi")] = GI_TABLE + "| 0 MIG 1g.24gb 19 4 1:1 |\n"
    gi_command = ("nvidia-smi", "vgpu", "-i", "0", "-gi")
    replies[(*gi_command, "3", "-ghm")] = "vGPU Heterogeneous Mode : Enabled"
    replies[(*gi_command, "4", "-ghm")] = "vGPU Heterogeneous Mode : Disabled"
    setup.ensure_sriov_and_mode(gpu, True)
    assert calls[-1] == (*gi_command, "4", "-shm", "1")
    with pytest.raises(setup.GPUError, match="while vGPUs are active"):
        setup.ensure_sriov_and_mode(gpu, False)
    assert (*gi_command, "3", "-shm", "0") not in calls


def test_render_systemd_and_desired_state(kernel, commands):
    gpu = setup.GPU("0", PF, "Enabled")
    host.ensure_systemd_unit([gpu], {PF: ["19"]}, True)

    unit = host.UNIT_FILE.read_text()
    assert "After=nvidia-persistenced.service nvidia-vgpu-mgr.service nvidia-vgpud.service" in unit
    assert f"Before={host.LXD_UNITS}" in unit
    assert f"WantedBy=multi-user.target {host.LXD_UNITS}" in unit
    assert "snap.lxd.daemon.unix.socket" not in unit
    assert f"ExecStart=/usr/bin/python3 {host.SETUP_SCRIPT} {host.DESIRED_FILE}" in unit
    assert json.loads(host.DESIRED_FILE.read_text()) == {
        "physical-gpus": [PF],
        "mig-layout": {PF: ["19"]},
        "heterogeneous-mode": True,
    }
    assert host.SETUP_SCRIPT.read_bytes() == Path(setup.__file__).read_bytes()
    assert commands[0] == [
        ("systemctl", "daemon-reload"),
        ("systemctl", "enable", host.UNIT_NAME),
    ]


@pytest.mark.parametrize("orchestrator", [False, True])
def test_pending_reboot_returns_before_preseed_and_withdraws_ready(orchestrator):
    with patch("microcloud.is_initialized", return_value=False):
        charm = _charm_stub()
        charm._network = MagicMock()
        charm._coordinator = MagicMock()
        charm._relations = MagicMock()
        charm._sessions = MagicMock()
        charm._network.ovn_uplink_interface.return_value = ("", None)
        charm._network.resolve_service_networks.return_value = None
        charm._network.service_addresses.return_value = {}
        charm.config["preconfigured-service-addresses"] = True
        charm._storage_ceph_paths.return_value = ([], None)
        charm._is_orchestrator.return_value = orchestrator
        charm._check_cluster_mode.return_value = None
        charm._ensure_nvidia_vgpu.return_value = Transient("Rebooting via juju-reboot")
        charm._reconcile_unit()
    charm._reconcile_orchestrator.assert_not_called()
    charm._reconcile_member.assert_not_called()
    charm._coordinator.publish_ready.assert_called_once_with(ready=False)
    charm._relations.publish_member.assert_called_once_with({}, ready=False)
    assert charm.unit.status == ops.WaitingStatus("Rebooting via juju-reboot")


def test_actions(monkeypatch):
    from charm import MicroCloudCharm

    monkeypatch.setattr("observability.Observability.log_slots", lambda _: [])
    ctx = testing.Context(MicroCloudCharm)
    state = testing.State(config={"nvidia-vgpu-enabled": True})
    monkeypatch.setattr(host, "status", lambda: {"iommu-enabled": True})
    ctx.run(ctx.on.action("gpu-status"), state)
    assert ctx.action_results == {"iommu-enabled": True}

    with patch.object(host, "configure_layout") as reconcile:
        ctx.run(ctx.on.action("reconcile-gpu", {"force": True}), state)
        reconcile.assert_called_once_with({}, False, force=True)
        with pytest.raises(testing.ActionFailed, match="nvidia-vgpu-enabled"):
            ctx.run(ctx.on.action("reconcile-gpu"), testing.State())


def test_boot_restores_mig_vfs_and_mixed_mode(kernel, commands):
    gpu = setup.GPU("0", PF, "Disabled")
    gpu.path.mkdir()
    (gpu.path / "sriov_totalvfs").write_text("1")
    (gpu.path / "sriov_numvfs").write_text("0")
    calls, replies = commands
    replies[QUERY] = f"0, {PCI}, Disabled\n"
    gi_mode = ("nvidia-smi", "vgpu", "-i", "0", "-gi", "3")
    query_mode = ("nvidia-smi", "-i", PF, "--query-gpu=mig.mode.current", "--format=csv,noheader")
    replies[("nvidia-smi", "-i", "0", "-q")] = "Heterogeneous Time-Slice Sizes : Supported"
    replies[(*MIG, "-lgip")] = PROFILE_TABLE
    replies[(*MIG, "-lgi")] = (1, "No GPU instances found")
    replies[(*MIG, "-dci")] = (1, "No compute instances found")
    replies[(*MIG, "-dgi")] = (1, "No GPU instances found")
    replies[(*gi_mode, "-ghm")] = "vGPU Heterogeneous Mode : Disabled"

    def enable_mig():
        replies[QUERY] = f"0, {PCI}, Enabled\n"
        replies[query_mode] = "Enabled"
        return ""

    def create_gi():
        replies[(*MIG, "-lgi")] = GI_TABLE
        return ""

    def enable_vfs():
        vf(gpu)
        return ""

    def enable_mixed_mode():
        replies[(*gi_mode, "-ghm")] = "vGPU Heterogeneous Mode : Enabled"
        return ""

    replies[("nvidia-smi", "-i", PF, "-mig", "1")] = enable_mig
    replies[(*MIG, "-cgi", "19")] = create_gi
    replies[(str(setup.SRIOV_MANAGE), "-e", PF)] = enable_vfs
    replies[(*gi_mode, "-shm", "1")] = enable_mixed_mode
    host.ensure_systemd_unit([gpu], {PF: ["19"]}, True)
    calls.clear()

    setup.restore(host.DESIRED_FILE)
    changes = [
        ("nvidia-smi", "-i", PF, "-mig", "1"),
        (*MIG, "-cgi", "19"),
        (str(setup.SRIOV_MANAGE), "-e", PF),
        (*gi_mode, "-shm", "1"),
    ]
    assert [command for command in calls if command in changes] == changes
    assert (gpu.path / "virtfn0" / "nvidia" / "current_vgpu_type").read_text() == "0"

    calls.clear()
    setup.restore(host.DESIRED_FILE)
    assert not any(command in changes for command in calls)
    assert (*MIG, "-dci") not in calls
    assert (*MIG, "-dgi") not in calls


def test_gpu_status_reports_gis_vfs_and_active_vgpus(kernel, commands, monkeypatch):
    gpu = setup.GPU("0", PF, "Enabled")
    vf(gpu, "560", gi_id=3)
    _, replies = commands
    replies[QUERY] = f"0, {PCI}, Enabled\n"
    replies[(*MIG, "-lgi")] = GI_TABLE
    replies[("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")] = "620.70.04\n"
    monkeypatch.setattr(host.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    (host.IOMMU_GROUPS / "1").mkdir()

    result = host.status()
    assert result["iommu-enabled"] is True
    assert result["manager-version"] == "620.70.04"
    [gpu_status] = json.loads(result["gpus"])
    assert gpu_status["mig-mode"] == "Enabled"
    assert gpu_status["gpu-instances"] == [
        {"profile-name": "1g.24gb", "profile-id": 19, "instance-id": 3}
    ]
    assert gpu_status["sriov-total-vfs"] == gpu_status["sriov-enabled-vfs"] == 1
    assert gpu_status["active-vgpus"] == [{"pci": "virtfn0", "type-id": 560, "gpu-instance-id": 3}]


def test_boot_waits_for_charm_gpu_reconciliation(kernel, commands, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    gpu = setup.GPU("0", PF, "Disabled")
    host.ensure_systemd_unit([gpu], {PF: []}, False)
    commands[1][QUERY] = f"0, {PCI}, Disabled\n"
    boot_entered_lock = Event()
    boot_reconciled = Event()
    flock = setup.fcntl.flock

    def track_boot_lock(fd, mode):
        if mode == setup.fcntl.LOCK_EX:
            boot_entered_lock.set()
        return flock(fd, mode)

    def reconcile(gpus, layout, heterogeneous):
        assert gpus == [gpu]
        boot_reconciled.set()

    monkeypatch.setattr(setup.fcntl, "flock", track_boot_lock)
    monkeypatch.setattr(setup, "reconcile", reconcile)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with setup.locked():
            boot = pool.submit(setup.restore, host.DESIRED_FILE)
            assert boot_entered_lock.wait(timeout=5)
            assert not boot_reconciled.is_set()
        boot.result(timeout=5)
    assert boot_reconciled.is_set()
