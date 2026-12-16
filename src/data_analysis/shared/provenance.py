"""What reproduces an analysis: the code's commit, the package versions, the arguments, and every file's checksum."""
import hashlib
import os
import platform
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FILE = "provenance.json"
PACKAGES = ["numpy", "pandas", "scipy", "statsmodels", "matplotlib"]


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checksums(paths, root):
    """{path relative to root: SHA-256} of each file"""
    return {os.path.relpath(path, root): file_sha256(path) for path in paths}


def _git(*command):
    try:
        return subprocess.run(["git", "-C", REPO, *command], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _versions():
    versions = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            versions[package] = __import__(package).__version__
        except ImportError:
            versions[package] = None
    return versions


def provenance(out, arguments, inputs, subfolders=()):
    """An analysis's record: inputs, {file read: its checksum} (checksums); and the checksum of every file written (out's own files, and
    every file under its subfolders named; not the record itself)"""
    written = [os.path.join(out, name) for name in sorted(os.listdir(out)) if os.path.isfile(os.path.join(out, name)) and name != FILE]
    for subfolder in subfolders:
        for root, _, names in sorted(os.walk(os.path.join(out, subfolder))):
            written += [os.path.join(root, name) for name in sorted(names)]
    return {"commit": _git("rev-parse", "HEAD"), "uncommitted_changes": bool(_git("status", "--porcelain", "--", "src")),
            "command": [os.path.basename(sys.executable)] + sys.argv, "arguments": arguments, "versions": _versions(),
            "machine": {"system": platform.system(), "architecture": platform.machine()},
            "inputs": inputs, "outputs": checksums(written, out)}
