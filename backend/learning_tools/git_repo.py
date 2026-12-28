"""
Read-only access to the git repository the catalogue is built from.

Every snippet comes from committed content: the generator reads files with `git show HEAD:<path>`,
never from the working copy, and refuses a file whose working copy differs from HEAD. Nothing here
writes to the repository.
"""

import subprocess
from functools import cached_property
from pathlib import Path


class GitError(RuntimeError):
    pass


class GitRepo:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def _git(self, *args: str, check: bool = True, input_bytes: bytes | None = None) -> subprocess.CompletedProcess:
        result = subprocess.run(
            ["git", "-C", str(self.root), *args], capture_output=True, input=input_bytes, check=False,
        )
        if check and result.returncode != 0:
            raise GitError(f"git {' '.join(args)} failed: {result.stderr.decode(errors='replace').strip()}")
        return result

    @cached_property
    def head(self) -> str:
        return self._git("rev-parse", "HEAD").stdout.decode().strip()

    def is_tracked(self, path: str) -> bool:
        return self._git("ls-files", "--error-unmatch", "--", path, check=False).returncode == 0

    def is_ignored(self, path: str) -> bool:
        # --no-index: also report paths that are ignored by a rule even if they are tracked.
        return self._git("check-ignore", "-q", "--no-index", "--", path, check=False).returncode == 0

    def in_head(self, path: str) -> bool:
        return self._git("cat-file", "-e", f"HEAD:{path}", check=False).returncode == 0

    def is_clean(self, path: str) -> bool:
        """The working copy (and index) of `path` equals HEAD."""
        return self._git("diff", "--quiet", "HEAD", "--", path, check=False).returncode == 0

    def show(self, path: str, rev: str = "HEAD") -> bytes:
        return self._git("show", f"{rev}:{path}").stdout

    def blob(self, path: str, rev: str = "HEAD") -> str:
        """The git blob hash of `path` as committed in `rev`."""
        return self._git("rev-parse", f"{rev}:{path}").stdout.decode().strip()

    def hash_object(self, path: str) -> str:
        """The blob hash git would give the working-copy file (`git hash-object`)."""
        return self._git("hash-object", "--", path).stdout.decode().strip()

    def last_commit(self, path: str) -> str:
        """The most recent commit (from HEAD) that changed `path`."""
        out = self._git("log", "-1", "--format=%H", "HEAD", "--", path).stdout.decode().strip()
        if not out:
            raise GitError(f"no commit touches {path}")
        return out

    def ls_files(self, prefix: str) -> list[str]:
        """Files under `prefix` as committed in HEAD."""
        out = self._git("ls-tree", "-r", "--name-only", "HEAD", "--", prefix).stdout.decode()
        return sorted(line for line in out.splitlines() if line)
