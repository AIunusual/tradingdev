"""Observe and stop subprocess identities, and run bounded development checks."""

from __future__ import annotations

import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryFile, mkdtemp
from typing import TYPE_CHECKING, Any

import psutil

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

CLEANUP_UNVERIFIED_EXIT_CODE = 86


class ProcessCleanupError(RuntimeError):
    """Subprocess cleanup could not be verified; retain affected workspaces."""

    code = "process_cleanup_unverified"

    def __init__(
        self,
        message: str,
        *,
        retained_workspaces: Iterable[Path] = (),
        interrupted: bool = False,
    ) -> None:
        super().__init__(message)
        self.retained_workspaces = tuple(
            dict.fromkeys(path.resolve() for path in retained_workspaces)
        )
        self.interrupted = interrupted

    def retain(self, root: Path, label: str) -> None:
        """Attach a workspace without replacing the original failure or cause."""
        path = root.resolve()
        if path not in self.retained_workspaces:
            self.retained_workspaces += (path,)
            self.args = (f"{self} {label} retained at {path}",)

    def payload(self) -> dict[str, object]:
        """Machine-readable CLI diagnostic; messages never control cleanup."""
        return {
            "code": self.code,
            "retained_workspaces": [str(path) for path in self.retained_workspaces],
            "interrupted": self.interrupted,
            "message": str(self),
        }


def report_cleanup_failure(error: ProcessCleanupError) -> int:
    """Emit one structured stderr event and the cleanup-specific exit status."""
    print(json.dumps(error.payload(), ensure_ascii=False), file=sys.stderr)
    return CLEANUP_UNVERIFIED_EXIT_CODE


class OutputLimitExceeded(subprocess.SubprocessError):
    """Captured output exceeded its configured byte ceiling."""


_CAPTURE_JOIN_SECONDS = 2.0
_CAPTURE_READ_SECONDS = 0.05


class _BoundedCapture:
    """Drain both child pipes while retaining only a bounded prefix."""

    def __init__(self, limit: int) -> None:
        if limit <= 0:
            raise ValueError("max_output_bytes must be positive")
        self.limit = limit
        self.exceeded = False
        self._stdout = bytearray()
        self._stderr = bytearray()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._reader_error: BaseException | None = None
        self._streams: list[Any] = []
        self._threads: list[threading.Thread] = []

    def attach(self, process: subprocess.Popen[bytes]) -> None:
        for stream, target in (
            (process.stdout, self._stdout),
            (process.stderr, self._stderr),
        ):
            assert stream is not None
            self._streams.append(stream)
            thread = threading.Thread(
                target=self._drain, args=(stream, target), daemon=True
            )
            thread.start()
            self._threads.append(thread)

    def _record_reader_error(self, error: BaseException) -> None:
        with self._lock:
            if self._reader_error is None:
                self._reader_error = error

    @property
    def reader_error(self) -> BaseException | None:
        with self._lock:
            return self._reader_error

    def _drain(self, stream: Any, target: bytearray) -> None:
        selector: selectors.BaseSelector | None = None
        try:
            selector = selectors.DefaultSelector()
            try:
                selector.register(stream, selectors.EVENT_READ)
            except (OSError, ValueError) as error:
                if not getattr(stream, "closed", False):
                    self._record_reader_error(error)
                return
            while not self._stop.is_set():
                try:
                    ready = selector.select(_CAPTURE_READ_SECONDS)
                except (OSError, ValueError) as error:
                    if self._stop.is_set() or getattr(stream, "closed", False):
                        return
                    self._record_reader_error(error)
                    return
                if not ready:
                    continue
                try:
                    chunk = stream.read(65536)
                except (OSError, ValueError) as error:
                    if self._stop.is_set() or getattr(stream, "closed", False):
                        return
                    self._record_reader_error(error)
                    return
                if not chunk:
                    return
                with self._lock:
                    remaining = self.limit - len(self._stdout) - len(self._stderr)
                    if remaining > 0:
                        target.extend(chunk[:remaining])
                    if len(chunk) > remaining:
                        self.exceeded = True
        except Exception as error:
            self._record_reader_error(error)
        finally:
            if selector is not None:
                selector.close()

    def finish(self) -> None:
        deadline = time.monotonic() + _CAPTURE_JOIN_SECONDS
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        if any(thread.is_alive() for thread in self._threads):
            self._stop.set()
            deadline = time.monotonic() + _CAPTURE_JOIN_SECONDS
            for thread in self._threads:
                thread.join(max(0.0, deadline - time.monotonic()))
            for stream in self._streams:
                with suppress(Exception):
                    stream.close()
            raise ProcessCleanupError(
                "Captured output reader was still active at the cleanup deadline"
            )
        for stream in self._streams:
            with suppress(Exception):
                stream.close()
        if self._reader_error is not None:
            raise ProcessCleanupError(
                f"Captured output reader failed: {self._reader_error}"
            ) from self._reader_error

    def text(self) -> tuple[str, str]:
        return (
            bytes(self._stdout).decode("utf-8", errors="replace"),
            bytes(self._stderr).decode("utf-8", errors="replace"),
        )

    def timeout_output(self) -> tuple[bytes, bytes]:
        stdout, stderr = self.text()
        return stdout.encode("utf-8"), stderr.encode("utf-8")


@contextmanager
def process_workspace(*, prefix: str, label: str) -> Generator[Path]:
    """Remove temporary files only when subprocess cleanup is verified."""
    root = Path(mkdtemp(prefix=prefix))
    retained = False
    try:
        yield root
    except ProcessCleanupError as error:
        retained = True
        error.retain(root, label)
        raise
    finally:
        if not retained:
            shutil.rmtree(root)


_GRACE_SECONDS = 5.0
_STOP_SECONDS = 3.0
_POLL_SECONDS = 0.02


def process_identity(pid: int) -> psutil.Process | None:
    """Capture a PID and creation time for safe observation and signalling."""
    try:
        return psutil.Process(pid)
    except psutil.NoSuchProcess:
        return None


def _alive(process: psutil.Process) -> bool:
    try:
        return bool(process.is_running() and process.status() != psutil.STATUS_ZOMBIE)
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied, PermissionError:
        return bool(process.is_running())


def _observe(known: set[psutil.Process]) -> bool:
    complete = True
    for process in tuple(known):
        if _alive(process):
            try:
                known.update(process.children(recursive=True))
            except psutil.NoSuchProcess:
                pass
            except psutil.AccessDenied, PermissionError:
                complete = False
    return complete


def process_descendants(process: psutil.Process | None) -> set[psutil.Process]:
    """Observe descendants, failing when permissions prevent verification."""
    known = {process} if process is not None else set()
    if not _observe(known):
        raise RuntimeError(
            "Process inspection was denied; descendant tracking is unverified"
        )
    if process is not None:
        known.discard(process)
    return known


def _signal_leader(leader: psutil.Process | None, sig: signal.Signals) -> None:
    if leader is None or not _alive(leader):
        return
    try:
        if os.getpgid(leader.pid) == leader.pid:
            os.killpg(leader.pid, sig)
            return
    except ProcessLookupError, PermissionError:
        pass
    with suppress(psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
        leader.send_signal(sig)


def terminate_tree(
    leader: psutil.Process | None,
    descendants: set[psutil.Process] | None = None,
    *,
    wait_seconds: float = _STOP_SECONDS,
    discover: Callable[[], Iterable[psutil.Process]] | None = None,
) -> None:
    """Stop known identities, reporting denied inspection or surviving processes.

    Continue observing all known descendants during teardown, including children
    in independent sessions. When a discover callback is supplied, refresh the
    known set through the end of teardown so a member that exits after creating
    a replacement child cannot hide that child from cleanup. Never signal an
    exited leader's process group.
    """
    known = set(descendants or ())
    if leader is not None:
        known.add(leader)

    def refresh() -> None:
        if discover is not None:
            known.update(discover())

    refresh()
    inspection_complete = _observe(known)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        refresh()
        if not any(_alive(process) for process in known):
            break
        _signal_leader(leader, sig)
        for process in known:
            if _alive(process):
                with suppress(
                    psutil.NoSuchProcess, psutil.AccessDenied, PermissionError
                ):
                    process.send_signal(sig)
        deadline = time.monotonic() + wait_seconds
        while True:
            refresh()
            if not any(_alive(process) for process in known):
                break
            inspection_complete = _observe(known) and inspection_complete
            if time.monotonic() >= deadline:
                break
            time.sleep(_POLL_SECONDS)
    refresh()
    survivors = sorted(process.pid for process in known if _alive(process))
    if survivors:
        raise ProcessCleanupError(f"Could not terminate subprocesses: {survivors}")
    if not inspection_complete:
        raise ProcessCleanupError(
            "Process inspection was denied; descendant cleanup is unverified"
        )


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
    stdout: Any = None,
    stderr: Any = None,
    capture: _BoundedCapture | None = None,
) -> int:
    if not _observe({psutil.Process()}):
        raise RuntimeError(
            "Process inspection access is required before running checks"
        )
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=stdout,
        stderr=stderr,
        start_new_session=True,
        bufsize=0 if capture is not None else -1,
    )
    leader: psutil.Process | None = None
    known: set[psutil.Process] = set()
    failure: BaseException | None = None
    try:
        leader = process_identity(process.pid)
        if leader is not None:
            known.add(leader)
        if capture is not None:
            capture.attach(process)
        deadline = time.monotonic() + timeout
        while process.poll() is None:
            if not _observe(known):
                raise ProcessCleanupError(
                    "Process inspection access is required to track check subprocesses"
                )
            # Inspection can outlast the command. Preserve an observed exit
            # before attributing the observer's delay to the child timeout.
            if process.poll() is not None:
                break
            if capture is not None:
                if capture.exceeded:
                    raise OutputLimitExceeded(
                        f"Captured output exceeded {capture.limit} bytes"
                    )
                reader_error = capture.reader_error
                if reader_error is not None:
                    raise ProcessCleanupError(
                        f"Captured output reader failed: {reader_error}"
                    ) from reader_error
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(command, timeout)
            time.sleep(_POLL_SECONDS)
    except BaseException as error:
        failure = error
        if isinstance(error, (subprocess.TimeoutExpired, KeyboardInterrupt)):
            _signal_leader(leader, signal.SIGINT)
            deadline = time.monotonic() + _GRACE_SECONDS
            while process.poll() is None and time.monotonic() < deadline:
                _observe(known)
                time.sleep(_POLL_SECONDS)
    finally:
        termination_error: ProcessCleanupError | None = None
        capture_error: ProcessCleanupError | None = None
        try:
            try:
                terminate_tree(leader, known)
            except ProcessCleanupError as error:
                termination_error = error
        finally:
            if process.poll() is not None:
                process.wait()
            if capture is not None:
                try:
                    capture.finish()
                except ProcessCleanupError as error:
                    capture_error = error
        if failure is not None:
            if (
                termination_error is None
                and capture_error is not None
                and isinstance(failure, ProcessCleanupError)
                and failure.__cause__ is not None
                and failure.__cause__ is capture_error.__cause__
            ):
                raise failure
            if termination_error is not None or capture_error is not None:
                detail = f"{type(failure).__name__}: {failure}; "
                if termination_error is not None and capture_error is not None:
                    detail += (
                        f"cleanup failed: {termination_error}; "
                        f"capture cleanup failed: {capture_error}"
                    )
                elif termination_error is not None:
                    detail += f"cleanup failed: {termination_error}"
                else:
                    assert capture_error is not None
                    detail += f"cleanup failed: {capture_error}"
                raise ProcessCleanupError(
                    detail,
                    retained_workspaces=(
                        *(
                            termination_error.retained_workspaces
                            if termination_error is not None
                            else ()
                        ),
                        *(
                            capture_error.retained_workspaces
                            if capture_error is not None
                            else ()
                        ),
                    ),
                    interrupted=isinstance(failure, KeyboardInterrupt)
                    or (termination_error is not None and termination_error.interrupted)
                    or (capture_error is not None and capture_error.interrupted),
                ) from failure
        elif termination_error is not None and capture_error is not None:
            raise ProcessCleanupError(
                f"cleanup failed: {termination_error}; "
                f"capture cleanup failed: {capture_error}",
                retained_workspaces=(
                    *termination_error.retained_workspaces,
                    *capture_error.retained_workspaces,
                ),
                interrupted=termination_error.interrupted or capture_error.interrupted,
            ) from termination_error
        elif termination_error is not None:
            raise termination_error
        elif capture_error is not None:
            raise capture_error
    if failure is not None:
        if process.returncode == CLEANUP_UNVERIFIED_EXIT_CODE:
            raise ProcessCleanupError(
                f"{type(failure).__name__}: {failure}; "
                "the child check reported unverified subprocess cleanup.",
                interrupted=isinstance(failure, KeyboardInterrupt),
            ) from failure
        raise failure
    if capture is not None and capture.exceeded:
        raise OutputLimitExceeded(f"Captured output exceeded {capture.limit} bytes")
    assert process.returncode is not None
    return process.returncode


def run_checked(
    command: list[str], *, cwd: Path, env: dict[str, str], timeout: float
) -> None:
    """Run a check, allowing teardown on interruption before stopping descendants."""
    returncode = _run(command, cwd=cwd, env=env, timeout=timeout)
    if returncode == CLEANUP_UNVERIFIED_EXIT_CODE:
        raise ProcessCleanupError(
            "The child check reported unverified subprocess cleanup."
        )
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def run_captured(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
    max_output_bytes: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Capture output without pipe backpressure, with the same descendant cleanup."""
    if max_output_bytes is not None:
        capture = _BoundedCapture(max_output_bytes)
        try:
            returncode = _run(
                command,
                cwd=cwd,
                env=env,
                timeout=timeout,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                capture=capture,
            )
        except subprocess.TimeoutExpired as error:
            error.output, error.stderr = capture.timeout_output()
            raise
        stdout_text, stderr_text = capture.text()
        return subprocess.CompletedProcess(
            command, returncode, stdout_text, stderr_text
        )
    with (
        TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as stdout,
        TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as stderr,
    ):
        try:
            returncode = _run(
                command,
                cwd=cwd,
                env=env,
                timeout=timeout,
                stdout=stdout,
                stderr=stderr,
            )
        except subprocess.TimeoutExpired as error:
            stdout.seek(0)
            stderr.seek(0)
            error.output = stdout.read().encode("utf-8")
            error.stderr = stderr.read().encode("utf-8")
            raise
        stdout.seek(0)
        stderr.seek(0)
        return subprocess.CompletedProcess(
            command, returncode, stdout.read(), stderr.read()
        )
