"""Requirements-based managed runtimes for Linux.

Windows installs audited, hash-pinned win_amd64 wheels from
installer/runtime-lock.json. Those pins are Windows-only, so this module
builds the same managed layout on Linux from the readable pins in
requirements/ plus the PyTorch CUDA wheel index:

    runtime/        base CPython 3.10 + runtime-shared.txt (torch cu128)
    runtime_gui/    PySide6 overlay on the base (like the Windows gui group)
    runtime_exmr/   base CPython 3.12 + runtime-exmr.txt

The Face Landmarker overlay installs on demand (mocap/face_runtime.py).
Versions still match mocap/runtime_registry.PROFILES, whose activate()
checks remain the contract.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE_PYTHON = '3.10.22'
EXMR_PYTHON = '3.12.10'
TORCH_INDEX = 'https://download.pytorch.org/whl/cu128'
UV_SHA256 = 'eadd9d27c134ab5ad1ffd4473b97a741407f3ea238288f03121fc4deddf90220'


def setup_dir() -> Path:
    return ROOT / '.setup'


def uv_path() -> Path:
    uv = setup_dir() / 'bootstrap-git' / 'uv'
    if not uv.is_file():
        raise RuntimeError('The uv bootstrap is missing. Run install.sh again.')
    return uv


def python_dir(version: str) -> Path:
    folder = setup_dir() / 'python' / f'cpython-{version}-linux-x86_64-gnu'
    if not folder.is_dir():
        subprocess.run([str(uv_path()), 'python', 'install', version,
                        '--install-dir', str(setup_dir() / 'python'), '--no-bin',
                        '--no-registry', '--no-config'], check=True)
    return folder


def interpreter(folder: Path, version: str) -> Path:
    python = folder / 'bin' / ('python3.' + version.rpartition('.')[0])
    if not python.is_file():
        raise RuntimeError('Managed Python ' + version + ' is incomplete. Run install.sh again.')
    return python


def _pip(uv, python, destination, requirements, extra=()):
    """Install requirement files into a managed folder."""
    command = [str(uv), 'pip', 'install', '--python', str(python),
               '--index-url', TORCH_INDEX, '--extra-index-url', 'https://pypi.org/simple',
               '--target', str(destination), '-r', *requirements]
    command.extend(extra)
    subprocess.run(command, check=True, cwd=str(ROOT))


def build_base(target: str, version: str, requirements):
    """A base runtime: a private CPython copy with its packages inside."""
    folder = python_dir(version)
    destination = ROOT / target
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(folder, destination, symlinks=True)
    python = interpreter(destination, version)
    # Install into the copied interpreter's own site-packages.
    site = destination / 'lib' / f'python{version.rpartition(".")[0]}' / 'site-packages'
    _pip(uv_path(), python, site, requirements)
    return destination


def build_overlay(target: str, version: str, requirements):
    """An overlay directory on top of a base runtime (uv pip --target)."""
    base = python_dir(version)
    python = interpreter(base, version)
    destination = ROOT / target
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    _pip(uv_path(), python, destination, requirements)


def install():
    build_base('runtime', BASE_PYTHON, [str(ROOT / 'requirements/runtime-shared.txt')])
    build_overlay('runtime_gui', BASE_PYTHON, ['PySide6==6.8.3'])
    build_base('runtime_exmr', EXMR_PYTHON, [str(ROOT / 'requirements/runtime-exmr.txt')])


def write_state():
    """The source-contract state launch_live.py verifies before starting."""
    import hashlib

    def sha(path):
        return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()

    state = {
        'lock_sha256': sha('installer/runtime-lock.json'),
        'registry_sha256': sha('mocap/runtime_registry.py'),
        'support_sha256': sha('installer/git-support-lock.json'),
        'assets_sha256': sha('installer/external-assets.json'),
    }
    pending = setup_dir() / 'git-runtime-state.json'
    pending.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text(json.dumps(state, indent=2), encoding='utf8')
    (ROOT / 'SETUP_RECEIPT.json').write_text(json.dumps(
        dict(schema=1, platform='linux', runtimes=['runtime', 'runtime_gui', 'runtime_exmr']),
        indent=2), encoding='utf8')


if __name__ == '__main__':
    install()
    write_state()
    print('Linux runtimes ready. Start with ./RGBMoCapLive.sh', flush=True)
