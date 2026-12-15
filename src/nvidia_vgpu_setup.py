# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Reconcile the host GPU layout from Juju or the standalone boot service."""

import fcntl
import json
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

PCI_DEVICES = Path("/sys/bus/pci/devices")
SRIOV_MANAGE = Path("/usr/lib/nvidia/sriov-manage")
LOCK_FILE = Path("/run/microcloud-nvidia-vgpu.lock")
PCI_ADDRESS = re.compile(r"(?:0000)?([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])")
EMPTY_INSTANCES = re.compile(r"no (?:compute|gpu) instances? found\b", re.IGNORECASE)


class GPUError(Exception):
    """Report a provisioning problem that needs operator attention."""


def run(*args: str, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    """Run a bounded command and capture the diagnostics."""
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)


def succeeded(result: subprocess.CompletedProcess[str]) -> str:
    """Return stdout or report a failed GPU command."""
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise GPUError(f"{' '.join(result.args)} failed (exit {result.returncode}): {detail}")
    return result.stdout


@contextmanager
def locked(*, blocking: bool = False) -> Iterator[None]:
    """Serialize host GPU provisioning across the boot service and charm hooks."""
    fd = os.open(LOCK_FILE, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def parse_mig_config(raw: str) -> dict[str, list[str]]:
    """Validate selectors and profile syntax before changing the host."""
    try:
        config = json.loads(raw) if raw else {}
    except ValueError as exc:
        raise GPUError(f"Invalid nvidia-mig-config JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise GPUError("nvidia-mig-config must map GPU selectors to profile lists")

    parsed = {}
    for selector, profiles in config.items():
        pci = PCI_ADDRESS.fullmatch(selector.lower())
        if selector == "*":
            key = selector
        elif pci:
            key = pci[1]
        elif re.fullmatch(r"[0-9]+", selector):
            key = str(int(selector))
        else:
            raise GPUError(f"Invalid GPU selector {selector!r} in nvidia-mig-config")

        if not isinstance(profiles, list) or not all(
            isinstance(profile, (str, int))
            and re.fullmatch(r"(?:MIG )?[0-9][0-9A-Za-z.+_-]*", str(profile))
            for profile in profiles
        ):
            raise GPUError(f"nvidia-mig-config selector {selector!r} needs a list of MIG profiles")
        if key in parsed:
            raise GPUError(f"Duplicate GPU selector {selector!r} in nvidia-mig-config")
        parsed[key] = [str(profile).removeprefix("MIG ") for profile in profiles]
    return parsed


def read_count(path: Path) -> int:
    """Read an SR-IOV counter or return zero for a device without SR-IOV."""
    try:
        return int(path.read_text().strip())
    except FileNotFoundError:
        return 0


@dataclass(frozen=True)
class GPU:
    """The driver and sysfs inventory for a physical NVIDIA GPU."""

    index: str
    pci: str
    mig_mode: str

    @property
    def path(self) -> Path:
        return PCI_DEVICES / self.pci

    def vfs(self) -> list[Path]:
        """Get VF links for the GPU."""
        return sorted(self.path.glob("virtfn[0-9]*"))

    def active_vfs(self) -> list[tuple[str, int, int | None]]:
        """Get the assigned type and optional GI for every active vendor VF."""
        return active_vfs(self.vfs())


def active_vfs(vfs: Iterator[Path] | list[Path]) -> list[tuple[str, int, int | None]]:
    """Read vGPU assignment information from VF sysfs directories."""
    result = []
    for vf in vfs:
        nvidia = vf / "nvidia"
        type_path = nvidia / "current_vgpu_type"
        try:
            vgpu_type = int(type_path.read_text().strip())
        except FileNotFoundError:
            continue
        if not vgpu_type:
            continue
        try:
            gi_id = int((nvidia / "gpu_instance_id").read_text().strip())
        except (FileNotFoundError, ValueError):
            gi_id = -1
        result.append((vf.resolve().name, vgpu_type, gi_id if 0 <= gi_id < 0xFFFFFFFF else None))
    return result


def discover() -> list[GPU]:
    """Discover physical GPUs and normalize their addresses to Linux BDFs."""
    output = succeeded(
        run("nvidia-smi", "--query-gpu=index,pci.bus_id,mig.mode.current", "--format=csv,noheader")
    )
    gpus = []
    for line in output.splitlines():
        index, address, mode = (field.strip() for field in line.split(","))
        pci = PCI_ADDRESS.fullmatch(address.lower())
        if not pci or not index.isdecimal():
            raise GPUError(f"Unexpected nvidia-smi GPU inventory row: {line}")
        gpus.append(GPU(index, pci[1], mode))
    if not gpus:
        raise GPUError("No NVIDIA GPUs found")
    return gpus


def select_layout(gpus: list[GPU], config: dict[str, list[str]]) -> dict[str, list[str] | None]:
    """Resolve the desired layouts, with explicit selectors taking precedence."""
    by_selector = {gpu.pci: gpu for gpu in gpus} | {gpu.index: gpu for gpu in gpus}
    layout: dict[str, list[str] | None] = {gpu.pci: None for gpu in gpus}
    for gpu in gpus:
        if gpu.mig_mode in ("Enabled", "Disabled"):
            layout[gpu.pci] = [] if not config else config.get("*")

    if "*" in config and all(profiles is None for profiles in layout.values()):
        raise GPUError("No MIG-capable NVIDIA GPUs match the wildcard selector")
    for selector, profiles in config.items():
        if selector == "*":
            continue
        gpu = by_selector.get(selector)
        if gpu is None:
            raise GPUError(f"Unknown NVIDIA GPU selector {selector!r} in nvidia-mig-config")
        if gpu.mig_mode not in ("Enabled", "Disabled"):
            raise GPUError(f"GPU {gpu.pci} does not support MIG")
        layout[gpu.pci] = profiles
    return layout


def mig_rows(result: subprocess.CompletedProcess[str]) -> list[list[str]]:
    """Read data rows from NVIDIA's MIG profiles or instances table."""
    output = result.stdout + "\n" + result.stderr
    if result.returncode and not EMPTY_INSTANCES.search(output):
        succeeded(result)
    rows = []
    for line in result.stdout.splitlines():
        columns = line.strip().strip("|").split()
        if len(columns) >= 4 and columns[0].isdecimal() and columns[1] == "MIG":
            rows.append(columns[2:])
    return rows


def gpu_instances(gpu: GPU) -> list[tuple[str, int, int]]:
    """Return each GPU Instance's profile name, profile ID and instance ID."""
    result = run("nvidia-smi", "mig", "-i", gpu.pci, "-lgi")
    return [(row[0], int(row[1]), int(row[2])) for row in mig_rows(result)]


def set_mig_mode(gpu: GPU, enabled: bool) -> None:
    result = run("nvidia-smi", "-i", gpu.pci, "-mig", str(int(enabled)))
    if "pending" in (result.stdout + result.stderr).lower():
        state = "enable" if enabled else "disable"
        raise GPUError(f"MIG {state} pending on {gpu.pci}; stop processes using GPU or reboot")
    succeeded(result)
    mode = succeeded(
        run("nvidia-smi", "-i", gpu.pci, "--query-gpu=mig.mode.current", "--format=csv,noheader")
    ).strip()
    if mode != ("Enabled" if enabled else "Disabled"):
        raise GPUError(f"NVIDIA driver did not apply the requested MIG mode on {gpu.pci}")


def disable_vfs(gpu: GPU) -> None:
    if read_count(gpu.path / "sriov_numvfs"):
        succeeded(run(str(SRIOV_MANAGE), "-d", gpu.pci))


def destroy_instances(gpu: GPU) -> None:
    for action in ("-dci", "-dgi"):
        result = run("nvidia-smi", "mig", "-i", gpu.pci, action)
        if not EMPTY_INSTANCES.search(result.stdout + "\n" + result.stderr):
            succeeded(result)


def ensure_mig(gpu: GPU, profiles: list[str], *, force: bool) -> None:
    """Apply the desired profile multiset without disturbing matching layouts."""
    enabled = gpu.mig_mode == "Enabled"
    if not profiles:
        if enabled:
            if not force and gpu.active_vfs():
                raise GPUError(f"Cannot disable MIG on {gpu.pci} while vGPUs are active")
            disable_vfs(gpu)
            destroy_instances(gpu)
            set_mig_mode(gpu, False)
        return

    if not enabled:
        if gpu.active_vfs():
            raise GPUError(f"Cannot enable MIG on {gpu.pci} while vGPUs are active")
        disable_vfs(gpu)
        set_mig_mode(gpu, True)

    available = {}
    for row in mig_rows(run("nvidia-smi", "mig", "-i", gpu.pci, "-lgip")):
        name, profile_id = row[:2]
        available[name] = profile_id
        available[profile_id] = profile_id
    try:
        desired = [available[profile] for profile in profiles]
    except KeyError as exc:
        raise GPUError(f"MIG profile {exc} is unavailable on {gpu.pci}") from exc
    current = [str(profile_id) for _, profile_id, _ in gpu_instances(gpu)]
    if Counter(current) == Counter(desired):
        return

    if not force and gpu.active_vfs():
        raise GPUError(
            f"MIG layout change on {gpu.pci} blocked by active vGPUs. "
            "Evacuate VMs or run reconcile-gpu force=true"
        )
    disable_vfs(gpu)
    destroy_instances(gpu)
    succeeded(run("nvidia-smi", "mig", "-i", gpu.pci, "-cgi", ",".join(desired)))


def query_field(output: str, field: str) -> str:
    for line in output.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == field:
            return value.strip()
    return ""


def ensure_sriov_and_mode(gpu: GPU, heterogeneous: bool) -> None:
    """Enable NVIDIA vendor VFs and reconcile supported mixed-size mode."""
    if not read_count(gpu.path / "sriov_totalvfs"):
        return
    if not read_count(gpu.path / "sriov_numvfs"):
        succeeded(run(str(SRIOV_MANAGE), "-e", gpu.pci))
    vfs = gpu.vfs()
    for vf in [gpu.path / "virtfn0", *vfs]:
        if not (vf / "nvidia" / "current_vgpu_type").is_file():
            raise GPUError(
                f"VF {vf.resolve().name} on {gpu.pci} is missing nvidia/current_vgpu_type. "
                "Verify the Ubuntu 24.04+/26.04 NVIDIA vGPU Manager"
            )

    info = succeeded(run("nvidia-smi", "-i", gpu.index, "-q"))
    if query_field(info, "Heterogeneous Time-Slice Sizes") != "Supported":
        return

    instances = gpu_instances(gpu) if gpu.mig_mode == "Enabled" else []
    gi_ids = [gi_id for _, _, gi_id in instances] if gpu.mig_mode == "Enabled" else [None]
    desired = "Enabled" if heterogeneous else "Disabled"
    for gi_id in gi_ids:
        args = ("nvidia-smi", "vgpu", "-i", gpu.index)
        if gi_id is not None:
            args += ("-gi", str(gi_id))
            info = succeeded(run(*args, "-ghm"))
        current = query_field(info, "vGPU Heterogeneous Mode")
        if current == desired:
            continue
        if current not in ("Enabled", "Disabled"):
            raise GPUError(f"Cannot read vGPU heterogeneous mode on {gpu.pci} (GI {gi_id})")
        if any(
            gi_id is None or active_gi in (None, gi_id) for _, _, active_gi in gpu.active_vfs()
        ):
            raise GPUError(f"Cannot change heterogeneous mode on {gpu.pci} while vGPUs are active")
        succeeded(run(*args, "-shm", str(int(heterogeneous))))


def reconcile(
    gpus: list[GPU],
    layout: dict[str, list[str] | None],
    heterogeneous: bool,
    *,
    force: bool = False,
) -> None:
    """Apply the desired host configuration to the supplied physical GPUs."""
    for gpu in gpus:
        profiles = layout[gpu.pci]
        if profiles is not None:
            ensure_mig(gpu, profiles, force=force)
    updated = {gpu.pci: gpu for gpu in discover()}
    for gpu in gpus:
        if gpu.pci not in updated:
            raise GPUError(f"NVIDIA GPU {gpu.pci} disappeared during MIG reconciliation")
        ensure_sriov_and_mode(updated[gpu.pci], heterogeneous)


def restore(config_file: Path) -> None:
    """Load and restore the persisted NVIDIA configuration after driver initialization."""
    # Keep the systemd job pending if Juju is already provisioning the host.
    with locked(blocking=True):
        config = json.loads(config_file.read_text())
        inventory = {gpu.pci: gpu for gpu in discover()}
        try:
            managed = [inventory[pci] for pci in config["physical-gpus"]]
        except KeyError as exc:
            raise GPUError(f"Configured NVIDIA GPU {exc} is missing") from exc
        reconcile(managed, config["mig-layout"], config["heterogeneous-mode"])


if __name__ == "__main__":
    try:
        restore(Path(sys.argv[1]))
    except (GPUError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"NVIDIA vGPU setup failed: {exc}")
