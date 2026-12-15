# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Prepare NVIDIA vGPU hosts before they join MicroCloud."""

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import nvidia_vgpu_setup as setup
from problems import Transient

STATE_FILE = Path("/var/lib/microcloud-operator/nvidia-vgpu-state.json")
DESIRED_FILE = Path("/etc/microcloud-operator/nvidia-vgpu.json")
SETUP_SCRIPT = Path("/usr/local/libexec/microcloud-nvidia-vgpu-setup.py")
UNIT_NAME = "microcloud-nvidia-vgpu.service"
UNIT_FILE = Path("/etc/systemd/system") / UNIT_NAME
IOMMU_GROUPS = Path("/sys/kernel/iommu_groups")
KVM = Path("/dev/kvm")
CPUINFO = Path("/proc/cpuinfo")
MODULES = Path("/proc/modules")
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
GRUB_FILE = Path("/etc/default/grub.d/99-microcloud-iommu.cfg")
NOUVEAU_FILE = Path("/etc/modprobe.d/blacklist-nouveau.conf")
MANAGER = "nvidia-vgpu-mgr.service"
DRIVER_REBOOT = "NVIDIA vGPU Manager installed"
LXD_UNITS = "snap.lxd.daemon.service snap.lxd.activate.service"

HOST_ERRORS = (setup.GPUError, OSError, ValueError, subprocess.TimeoutExpired)


def write_file(path: Path, contents: bytes, mode: int = 0o644) -> bool:
    """Replace a changed file atomically, creating its parent if necessary."""
    if path.exists() and path.read_bytes() == contents and path.stat().st_mode & 0o777 == mode:
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(contents)
            file.flush()
            temporary.chmod(mode)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return True


def update_boot_file(path: Path, contents: bytes, *command: str) -> None:
    """Regenerate boot configuration when its input changes."""
    original = path.read_bytes() if path.exists() else None
    if not write_file(path, contents):
        return
    try:
        setup.succeeded(setup.run(*command, timeout=300))
    except HOST_ERRORS:
        # Keep the input retryable if the boot artifacts could not be rebuilt.
        if original is None:
            path.unlink(missing_ok=True)
        else:
            write_file(path, original)
        raise


def iommu_available() -> bool:
    return IOMMU_GROUPS.is_dir() and any(IOMMU_GROUPS.iterdir())


def module_loaded(name: str) -> bool:
    return any(
        line.split(maxsplit=1)[0] == name for line in MODULES.read_text().splitlines() if line
    )


class NvidiaVGPU:
    """Track package installation and host reboot requirements across hooks."""

    def __init__(self, *, auto_reboot: bool):
        self.auto_reboot = auto_reboot
        self.state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}

    def save(self) -> None:
        write_file(STATE_FILE, json.dumps(self.state, sort_keys=True).encode() + b"\n", 0o600)

    def request_reboot(self, reason: str) -> str:
        """Request Juju's end-of-hook reboot once for an unmet prerequisite."""
        if not self.auto_reboot:
            return f"{reason}. Reboot host to continue"

        boot_id = BOOT_ID.read_text().strip()
        if self.state.get("last_reboot_reason") == reason:
            if self.state.get("last_reboot_boot_id") != boot_id:
                return f"{reason} (persisted after reboot, check BIOS/Secure Boot)"
            return Transient(f"{reason}. Rebooting via juju-reboot")

        previous = self.state.copy()
        self.state.update(last_reboot_boot_id=boot_id, last_reboot_reason=reason)
        self.save()
        try:
            setup.succeeded(setup.run("juju-reboot"))
        except HOST_ERRORS:
            self.state = previous
            self.save()
            raise
        return Transient(f"{reason}. Rebooting via juju-reboot")

    def clear_reboot(self, reason: str) -> None:
        if self.state.get("last_reboot_reason") == reason:
            self.state.pop("last_reboot_reason")
            self.state.pop("last_reboot_boot_id")
            self.save()

    def ensure_prerequisites(self) -> str | None:
        if not KVM.exists():
            return (
                "KVM acceleration (/dev/kvm) is not available. Check BIOS virtualization settings"
            )
        iommu_reason = "IOMMU enabled in GRUB"
        if not iommu_available():
            if platform.machine() != "x86_64":
                return "IOMMU groups are empty on this architecture. Enable SMMU/IOMMU in firmware"
            vendor = re.search(r"^vendor_id\s*:\s*(\w+)", CPUINFO.read_text(), re.MULTILINE)
            option = {"GenuineIntel": "intel_iommu=on", "AuthenticAMD": "amd_iommu=on"}.get(
                vendor[1] if vendor else ""
            )
            if option is None:
                return "IOMMU groups are empty and the x86 CPU vendor is unknown"
            contents = f'GRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT {option}"\n'
            update_boot_file(GRUB_FILE, contents.encode(), "update-grub")
            return self.request_reboot(iommu_reason)
        self.clear_reboot(iommu_reason)

        update_boot_file(
            NOUVEAU_FILE,
            b"blacklist nouveau\noptions nouveau modeset=0\n",
            "update-initramfs",
            "-u",
        )
        nouveau_reason = "nouveau driver is loaded"
        if module_loaded("nouveau"):
            return self.request_reboot(nouveau_reason)
        self.clear_reboot(nouveau_reason)
        return None

    def ensure_driver_installed(self, package: Path) -> str | None:
        if not package.is_file() or not package.stat().st_size:
            return "nvidia-vgpu-enabled=true requires the nvidia-vgpu-manager resource"
        with package.open("rb") as file:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                checksum.update(chunk)
        digest = checksum.hexdigest()

        installed = os.access(setup.SRIOV_MANAGE, os.X_OK)
        if self.state.get("driver_sha256") != digest or not installed:
            if setup.active_vfs(setup.PCI_DEVICES.glob("*/virtfn[0-9]*")):
                return "Cannot install the NVIDIA vGPU Manager while vGPUs are active"
            # Inspect both dependency metadata and package contents. NVIDIA's local
            # package may bundle DKMS sources under /usr/src.
            fields = setup.succeeded(
                setup.run("dpkg-deb", "-f", str(package), "Depends", "Pre-Depends")
            )
            files = setup.succeeded(setup.run("dpkg-deb", "-c", str(package)))
            if re.search(r"\bdkms\b", fields) or "/dkms.conf" in files:
                setup.succeeded(
                    setup.run(
                        "apt-get",
                        "install",
                        "-y",
                        f"linux-headers-{platform.release()}",
                        "dkms",
                        timeout=900,
                    )
                )
            setup.succeeded(
                setup.run("apt-get", "install", "-y", str(package.resolve()), timeout=900)
            )
            if not os.access(setup.SRIOV_MANAGE, os.X_OK):
                return (
                    f"NVIDIA vGPU Manager package did not install executable {setup.SRIOV_MANAGE}"
                )
            self.clear_reboot(DRIVER_REBOOT)
            self.state.update(
                driver_sha256=digest, driver_install_boot_id=BOOT_ID.read_text().strip()
            )
            self.save()

        installed_this_boot = (
            self.state.get("driver_install_boot_id") == BOOT_ID.read_text().strip()
        )
        if installed_this_boot:
            return self.request_reboot(DRIVER_REBOOT)
        if not module_loaded("nvidia_vgpu_vfio"):
            if shutil.which("mokutil"):
                secure_boot = setup.run("mokutil", "--sb-state")
                if "secureboot enabled" in secure_boot.stdout.lower():
                    return (
                        "nvidia_vgpu_vfio is not loaded with Secure Boot enabled. "
                        "Sign the NVIDIA kernel modules and enroll the signing key"
                    )
            return self.request_reboot(DRIVER_REBOOT)
        self.clear_reboot(DRIVER_REBOOT)

        services = [MANAGER]
        daemon = "nvidia-vgpud.service"
        if (
            setup.run("systemctl", "show", "-p", "LoadState", "--value", daemon).stdout.strip()
            == "loaded"
        ):
            services.append(daemon)
        for service in services:
            enabled = setup.run("systemctl", "is-enabled", service).stdout.strip()
            if enabled not in ("enabled", "static", "indirect", "alias"):
                setup.succeeded(setup.run("systemctl", "enable", service))
            active = setup.run("systemctl", "is-active", service).stdout.strip()
            if active != "active":
                if active == "inactive":
                    setup.succeeded(setup.run("systemctl", "start", "--no-block", service))
                return Transient(f"Waiting for {service}")
        if setup.run("nvidia-smi").returncode:
            return Transient("Waiting for NVIDIA vGPU Manager to respond to nvidia-smi")
        return None


def ensure_systemd_unit(
    gpus: list[setup.GPU], layout: dict[str, list[str] | None], heterogeneous: bool
) -> None:
    """Install the boot-time reconciler and order it ahead of LXD."""
    desired = {
        "physical-gpus": [gpu.pci for gpu in gpus],
        "mig-layout": layout,
        "heterogeneous-mode": heterogeneous,
    }
    write_file(SETUP_SCRIPT, Path(setup.__file__).read_bytes(), 0o755)
    write_file(DESIRED_FILE, json.dumps(desired, indent=2, sort_keys=True).encode() + b"\n")
    unit = f"""[Unit]
Description=Configure NVIDIA MIG and SR-IOV vGPU VFs for LXD
After=nvidia-persistenced.service {MANAGER} nvidia-vgpud.service
Wants=nvidia-persistenced.service {MANAGER}
Before={LXD_UNITS}
ConditionPathExists={setup.SRIOV_MANAGE}
ConditionPathExists={DESIRED_FILE}

[Service]
Type=oneshot
RemainAfterExit=yes
TimeoutStartSec=10min
ExecStart=/usr/bin/python3 {SETUP_SCRIPT} {DESIRED_FILE}

[Install]
WantedBy=multi-user.target {LXD_UNITS}
"""
    changed = write_file(UNIT_FILE, unit.encode())
    if changed or setup.run("systemctl", "is-enabled", UNIT_NAME).returncode:
        setup.succeeded(setup.run("systemctl", "daemon-reload"))
        setup.succeeded(setup.run("systemctl", "enable", UNIT_NAME))


def disable_persistence() -> None:
    """Stop provisioning at boot if the charm's NVIDIA support was disabled."""
    if UNIT_FILE.exists() and DESIRED_FILE.exists():
        setup.succeeded(setup.run("systemctl", "disable", "--now", UNIT_NAME))
        DESIRED_FILE.unlink()


def configure_layout(
    config: dict[str, list[str]], heterogeneous: bool, *, force: bool = False
) -> None:
    """Reconcile the discovered host and persist the successfully applied layout."""
    with setup.locked():
        gpus = setup.discover()
        layout = setup.select_layout(gpus, config)
        setup.reconcile(gpus, layout, heterogeneous, force=force)
        ensure_systemd_unit(gpus, layout, heterogeneous)


def status() -> dict[str, str | bool]:
    """Collect status for the gpu-status action without mutating the host."""
    data: dict[str, str | bool] = {"iommu-enabled": iommu_available()}
    if not shutil.which("nvidia-smi"):
        return data | {"manager-version": "unavailable", "gpus": "[]"}
    version = setup.succeeded(
        setup.run("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
    ).strip()
    gpus = [
        {
            "index": gpu.index,
            "pci": gpu.pci,
            "mig-mode": gpu.mig_mode,
            "gpu-instances": [
                {"profile-name": name, "profile-id": profile_id, "instance-id": instance_id}
                for name, profile_id, instance_id in setup.gpu_instances(gpu)
            ]
            if gpu.mig_mode == "Enabled"
            else [],
            "sriov-total-vfs": setup.read_count(gpu.path / "sriov_totalvfs"),
            "sriov-enabled-vfs": setup.read_count(gpu.path / "sriov_numvfs"),
            "active-vgpus": [
                {"pci": vf, "type-id": type_id, "gpu-instance-id": gi_id}
                for vf, type_id, gi_id in gpu.active_vfs()
            ],
        }
        for gpu in setup.discover()
    ]
    return data | {
        "manager-version": version.partition("\n")[0] or "unavailable",
        "gpus": json.dumps(gpus),
    }
