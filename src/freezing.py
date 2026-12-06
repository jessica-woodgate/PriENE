"""
Freezing: what a long piece of work (the final experiments, src/final_runs.py; a learning-parameter sweep, src/sweep/) records when it
starts, and checks every time it is launched again, so that its runs all come from the same code and the same files.

    record = frozen_state(files, repo)      # the commit, uncommitted code, every file's SHA-256, the machine and the versions
    problems = changes(record, files, repo) # what differs now (empty: nothing)

files maps a name (as the record keeps it) to the file's path. Code is CODE_PATHS of the repository: a change there that isn't committed
is refused at freezing unless allowed (and then recorded, with each changed file's contents' hash), and a different commit, different
uncommitted changes, or different package versions are refused at every later launch.
"""
import hashlib
import os
import subprocess
import sys
from .run_record import machine, package_versions

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#the repository's code, as freezing sees it: a change here changes what runs do
CODE_PATHS = ["src", "run.py", os.path.join("configs", "training")]


class FreezeError(ValueError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state(repo=REPO, code_paths=CODE_PATHS):
    """The repository's commit, and the code files (code_paths) with uncommitted changes"""
    def git(*arguments):
        result = subprocess.run(["git", "-C", repo, *arguments], capture_output=True, text=True)
        if result.returncode != 0:
            raise FreezeError(f"git {' '.join(arguments)} failed in {repo}: {result.stderr.strip()}")
        return result.stdout
    commit = git("rev-parse", "HEAD").strip()
    #a rename is listed as "old -> new": the file now is the new one
    dirty = [line[3:].split(" -> ")[-1] for line in git("status", "--porcelain", "--untracked-files=all", "--", *code_paths).splitlines()
             if line.strip()]
    return commit, dirty


def dirty_contents(dirty, repo=REPO):
    """Each uncommitted code file's SHA-256 (None: deleted), so that uncommitted changes allowed at freezing can be told from others"""
    return {path: sha256(os.path.join(repo, path)) if os.path.isfile(os.path.join(repo, path)) else None for path in sorted(dirty)}


def frozen_state(files, repo=REPO, allow_dirty=False):
    """
    What freezing records: the commit (refusing uncommitted code unless allow_dirty, which is recorded with the files and their
    contents' hashes), each file's SHA-256, the machine, the package versions and the Python
    """
    commit, dirty = git_state(repo)
    if dirty and not allow_dirty:
        raise FreezeError(f"uncommitted changes to code: {dirty}. Commit them first (or pass --allow-dirty, which is recorded)")
    return {"git_commit": commit, "allow_dirty": bool(allow_dirty), "dirty_files": dirty, "dirty_sha256": dirty_contents(dirty, repo),
            "machine": machine(), "packages": package_versions(), "python_executable": sys.executable,
            "files": {name: {"sha256": sha256(path)} for name, path in files.items()}}


def changes(record, files, repo=REPO):
    """
    What differs from a frozen record now: the commit; uncommitted code (unless it was frozen with it allowed, and then any other
    uncommitted change than the one frozen); the package versions; each file's hash
    """
    commit, dirty = git_state(repo)
    problems = []
    if commit != record["git_commit"]:
        problems.append(f"the code is at commit {commit[:10]}, not the frozen {record['git_commit'][:10]}")
    if dirty and not record["allow_dirty"]:
        problems.append(f"the code has uncommitted changes {dirty}, and it was frozen without --allow-dirty")
    elif record["allow_dirty"] and "dirty_sha256" in record and dirty_contents(dirty, repo) != record["dirty_sha256"]:
        problems.append("the code's uncommitted changes differ from those it was frozen with (--allow-dirty)")
    return problems + package_changes(record) + file_changes(record, files)


def package_changes(record):
    """Which package versions (and the Python's) differ from the frozen record's"""
    if "packages" not in record:
        return []
    now = package_versions()
    return [f"{name} is {now.get(name)}, not the frozen {version}" for name, version in sorted(record["packages"].items())
            if now.get(name) != version]


def file_changes(record, files):
    """Which of files (name -> path) differ from the frozen record's (by SHA-256): the files alone, not the code"""
    return [f"{name} has changed since it was frozen" for name, path in files.items()
            if name in record["files"] and sha256(path) != record["files"][name]["sha256"]]
