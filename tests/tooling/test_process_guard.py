"""Check-runner cleanup includes children that create independent sessions."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import TYPE_CHECKING

import psutil
import pytest
from tooling import process_guard
from tooling.process_guard import (
    CLEANUP_UNVERIFIED_EXIT_CODE,
    ProcessCleanupError,
    process_workspace,
    run_captured,
    run_checked,
)

if TYPE_CHECKING:
    from pytest import MonkeyPatch

_CHILD = "import time; time.sleep(60)"
_SPAWN = """\
import signal
import subprocess
import sys
import time
import os
from pathlib import Path

child = subprocess.Popen([sys.executable, '-c', sys.argv[1]], start_new_session=True)
Path('child.pid').write_text(str(child.pid))
Path('leader.pid').write_text(str(os.getpid()))
"""


@pytest.mark.parametrize("captured", [False, True])
def test_observation_delay_does_not_replace_a_completed_process_result(
    monkeypatch: MonkeyPatch, tmp_path: Path, captured: bool
) -> None:
    observed_exit = False
    elapsed = 0.0
    real_observe = process_guard._observe
    release = tmp_path / "release"

    def observe(known: set[psutil.Process]) -> bool:
        nonlocal observed_exit, elapsed
        complete = real_observe(known)
        if any(process.pid == os.getpid() for process in known):
            return complete
        if not observed_exit:
            children = [process for process in known if process.pid != os.getpid()]
            if children:
                assert len(children) == 1
                release.touch()
                # Observe completion without reaping: Popen must retain the real
                # exit status. Only the observer's delay crosses the fake deadline.
                os.waitid(os.P_PID, children[0].pid, os.WEXITED | os.WNOWAIT)
                observed_exit = True
                elapsed = 2.0
        return complete

    monkeypatch.setattr(process_guard, "_observe", observe)
    monkeypatch.setattr(
        process_guard,
        "time",
        SimpleNamespace(monotonic=lambda: elapsed, sleep=time.sleep),
    )
    exit_code = 7 if captured else 0
    command = [
        sys.executable,
        "-c",
        "import time\nfrom pathlib import Path\n"
        "while not Path('release').exists(): time.sleep(0.01)\n"
        f"raise SystemExit({exit_code})",
    ]
    if captured:
        result = run_captured(command, cwd=tmp_path, env=dict(os.environ), timeout=1)
        assert result.returncode == exit_code
    else:
        run_checked(command, cwd=tmp_path, env=dict(os.environ), timeout=1)
    assert observed_exit
    assert list(tmp_path.iterdir()) == [release]


def _assert_stopped(root: Path) -> None:
    for name in ("leader.pid", "child.pid"):
        pid = int((root / name).read_text())
        try:
            process = psutil.Process(pid)
            assert process.status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            pass


def _emergency_cleanup(root: Path) -> None:
    for name in ("leader.pid", "child.pid"):
        marker = root / name
        if marker.exists():
            with suppress(psutil.NoSuchProcess):
                process = psutil.Process(int(marker.read_text()))
                if _CHILD in process.cmdline():
                    process.kill()


@pytest.mark.parametrize("captured", [False, True])
def test_timeout_stops_independent_child_and_allows_leader_teardown(
    captured: bool,
) -> None:
    with TemporaryDirectory(prefix="tradingdev-process-test-") as directory:
        root = Path(directory)
        code = (
            _SPAWN
            + """\
print('started', flush=True)
print('diagnostic', file=sys.stderr, flush=True)
try:
    time.sleep(60)
except KeyboardInterrupt:
    Path('teardown.completed').write_text('done')
"""
        )
        try:
            with pytest.raises(subprocess.TimeoutExpired, match="timed out") as failure:
                runner = run_captured if captured else run_checked
                runner(
                    [sys.executable, "-c", code, _CHILD],
                    cwd=root,
                    env=dict(os.environ),
                    timeout=0.5,
                )
            if captured:
                assert failure.value.output == b"started\n"
                assert failure.value.stderr == b"diagnostic\n"
            assert (root / "teardown.completed").read_text() == "done"
            _assert_stopped(root)
        finally:
            _emergency_cleanup(root)
    assert not root.exists()


@pytest.mark.parametrize("returncode", [0, 7])
def test_captured_output_preserves_diagnostics_without_pipe_blocking(
    returncode: int,
) -> None:
    with TemporaryDirectory(prefix="tradingdev-process-test-") as directory:
        root = Path(directory)
        command = [
            sys.executable,
            "-c",
            "import sys; "
            "sys.stdout.write('out' * 100000); "
            "sys.stderr.write('err' * 100000); "
            f"sys.exit({returncode})",
        ]
        result = run_captured(command, cwd=root, env=dict(os.environ), timeout=5)
        assert result.args == command
        assert result.returncode == returncode
        assert result.stdout == "out" * 100000
        assert result.stderr == "err" * 100000
        assert list(root.iterdir()) == []
    assert not root.exists()


def test_bounded_capture_returns_output_within_limit(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-c",
        "import sys; print('out'); print('err', file=sys.stderr)",
    ]
    result = run_captured(
        command,
        cwd=tmp_path,
        env=dict(os.environ),
        timeout=5,
        max_output_bytes=1024,
    )

    assert result.returncode == 0
    assert result.stdout == "out\n"
    assert result.stderr == "err\n"


def test_bounded_capture_rejects_output_over_limit(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.write('o' * 200000); sys.stderr.write('e' * 200000)",
    ]

    with pytest.raises(process_guard.OutputLimitExceeded, match="1024"):
        run_captured(
            command,
            cwd=tmp_path,
            env=dict(os.environ),
            timeout=5,
            max_output_bytes=1024,
        )


def test_bounded_capture_shares_the_limit_across_both_streams(
    tmp_path: Path,
) -> None:
    command = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.write('o' * 600); sys.stderr.write('e' * 600)",
    ]

    with pytest.raises(process_guard.OutputLimitExceeded, match="1000"):
        run_captured(
            command,
            cwd=tmp_path,
            env=dict(os.environ),
            timeout=5,
            max_output_bytes=1000,
        )


def test_bounded_capture_requires_a_positive_limit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_output_bytes must be positive"):
        run_captured(
            [sys.executable, "-c", "pass"],
            cwd=tmp_path,
            env=dict(os.environ),
            timeout=5,
            max_output_bytes=0,
        )


def test_bounded_capture_stops_a_child_that_keeps_writing(tmp_path: Path) -> None:
    pid_path = tmp_path / "leader.pid"
    command = [
        sys.executable,
        "-c",
        "import os, sys, time\n"
        "from pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        "while True:\n"
        "    sys.stdout.write('x' * 65536)\n"
        "    sys.stdout.flush()\n"
        "    time.sleep(0.001)\n",
        _CHILD,
    ]
    started = time.monotonic()
    try:
        with pytest.raises(process_guard.OutputLimitExceeded, match="1024"):
            run_captured(
                command,
                cwd=tmp_path,
                env=dict(os.environ),
                timeout=3,
                max_output_bytes=1024,
            )
        assert time.monotonic() - started < 5
        assert not psutil.pid_exists(int(pid_path.read_text()))
    finally:
        _emergency_cleanup(tmp_path)


def test_bounded_capture_preserves_timeout_diagnostics(tmp_path: Path) -> None:
    pid_path = tmp_path / "leader.pid"
    command = [
        sys.executable,
        "-c",
        "import os, sys, time\nfrom pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        "print('started', flush=True)\n"
        "time.sleep(60)\n",
        _CHILD,
    ]
    try:
        with pytest.raises(subprocess.TimeoutExpired) as failure:
            run_captured(
                command,
                cwd=tmp_path,
                env=dict(os.environ),
                timeout=0.3,
                max_output_bytes=1024,
            )
        assert failure.value.output == b"started\n"
        assert not psutil.pid_exists(int(pid_path.read_text()))
    finally:
        _emergency_cleanup(tmp_path)


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_bounded_capture_counts_partial_chunk_before_eof(
    tmp_path: Path, stream: str
) -> None:
    pid_path = tmp_path / "leader.pid"
    command = [
        sys.executable,
        "-c",
        "import os, sys, time\nfrom pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"sys.{stream}.write('x' * 1025)\n"
        f"sys.{stream}.flush()\n"
        "time.sleep(30)\n",
        _CHILD,
    ]
    started = time.monotonic()
    try:
        with pytest.raises(process_guard.OutputLimitExceeded, match="1024"):
            run_captured(
                command,
                cwd=tmp_path,
                env=dict(os.environ),
                timeout=2,
                max_output_bytes=1024,
            )
        assert time.monotonic() - started < 1.5
        assert not psutil.pid_exists(int(pid_path.read_text()))
    finally:
        _emergency_cleanup(tmp_path)


def test_bounded_capture_retains_workspace_for_active_reader(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    descendant_pid = tmp_path / "child.pid"
    monkeypatch.setattr(process_guard, "_CAPTURE_JOIN_SECONDS", 0.05)
    monkeypatch.setattr(process_guard, "_CAPTURE_READ_SECONDS", 0.005)
    monkeypatch.setattr(
        process_guard, "terminate_tree", lambda leader, known=None: None
    )
    command = [
        sys.executable,
        "-c",
        "import subprocess, sys\nfrom pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)', sys.argv[1]])\n"
        f"Path({str(descendant_pid)!r}).write_text(str(child.pid))\n"
        "print('started', flush=True)\n",
        _CHILD,
    ]
    stack = ExitStack()
    try:
        with (
            pytest.raises(ProcessCleanupError, match="reader") as error,
            process_workspace(
                prefix="tradingdev-capture-test-", label="capture test"
            ) as workspace,
        ):
            stack.callback(shutil.rmtree, workspace, ignore_errors=True)
            run_captured(
                command,
                cwd=workspace,
                env=dict(os.environ),
                timeout=5,
                max_output_bytes=1024,
            )
        assert workspace.resolve() in error.value.retained_workspaces
        assert workspace.exists()
    finally:
        _emergency_cleanup(tmp_path)
        stack.close()


def test_bounded_capture_cleanup_failure_preserves_timeout(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setattr(process_guard, "_CAPTURE_JOIN_SECONDS", 0.05)
    monkeypatch.setattr(process_guard, "_CAPTURE_READ_SECONDS", 0.005)
    monkeypatch.setattr(
        process_guard, "terminate_tree", lambda leader, known=None: None
    )
    command = [
        sys.executable,
        "-c",
        "import subprocess, sys, time\nfrom pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)', sys.argv[1]], start_new_session=True)\n"
        f"Path({str(tmp_path / 'child.pid')!r}).write_text(str(child.pid))\n"
        "print('started', flush=True)\n"
        "time.sleep(30)\n",
        _CHILD,
    ]
    stack = ExitStack()
    try:
        with (
            pytest.raises(ProcessCleanupError, match="cleanup failed") as error,
            process_workspace(
                prefix="tradingdev-capture-timeout-", label="capture timeout"
            ) as workspace,
        ):
            stack.callback(shutil.rmtree, workspace, ignore_errors=True)
            run_captured(
                command,
                cwd=workspace,
                env=dict(os.environ),
                timeout=0.2,
                max_output_bytes=1024,
            )
        assert isinstance(error.value.__cause__, subprocess.TimeoutExpired)
        assert workspace.resolve() in error.value.retained_workspaces
        assert workspace.exists()
    finally:
        _emergency_cleanup(tmp_path)
        stack.close()


def test_bounded_capture_reader_ignores_closed_stream() -> None:
    capture = process_guard._BoundedCapture(1024)

    class ClosedStream:
        def fileno(self) -> int:
            raise ValueError("closed")

    capture._drain(ClosedStream(), bytearray())


def test_bounded_capture_finish_stops_reader_without_pipe_close(
    monkeypatch: MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    real_stream = os.fdopen(read_fd, "rb", buffering=0)

    class UnclosableStream:
        def fileno(self) -> int:
            return real_stream.fileno()

        def read(self, size: int) -> bytes:
            return real_stream.read(size)

        def close(self) -> None:
            return

    monkeypatch.setattr(process_guard, "_CAPTURE_JOIN_SECONDS", 0.02)
    monkeypatch.setattr(process_guard, "_CAPTURE_READ_SECONDS", 0.005)
    capture = process_guard._BoundedCapture(1024)
    stream = UnclosableStream()
    os.write(write_fd, b"x")
    capture._streams.append(stream)
    thread = threading.Thread(
        target=capture._drain, args=(stream, capture._stdout), daemon=True
    )
    thread.start()
    capture._threads.append(thread)
    try:
        with pytest.raises(ProcessCleanupError, match="reader"):
            capture.finish()
        assert not thread.is_alive()
    finally:
        real_stream.close()
        os.close(write_fd)
        thread.join(timeout=1)


@pytest.mark.parametrize("returncode", [0, 7])
@pytest.mark.parametrize("captured", [False, True])
def test_leader_exit_cleans_child_without_signalling_exited_group(
    monkeypatch: MonkeyPatch,
    returncode: int,
    captured: bool,
) -> None:
    def reject_group(pid: int, sig: int) -> None:
        pytest.fail(f"Signalled exited leader group {pid} with {sig}")

    monkeypatch.setattr(os, "killpg", reject_group)
    with TemporaryDirectory(prefix="tradingdev-process-test-") as directory:
        root = Path(directory)
        original_children = psutil.Process.children

        def observe_children(
            process: psutil.Process, recursive: bool = False
        ) -> list[psutil.Process]:
            children: list[psutil.Process] = original_children(
                process, recursive=recursive
            )
            marker = root / "child.pid"
            if marker.exists() and int(marker.read_text()) in {
                child.pid for child in children
            }:
                (root / "observed").touch()
            return children

        monkeypatch.setattr(psutil.Process, "children", observe_children)
        command = [
            sys.executable,
            "-c",
            _SPAWN
            + "while not Path('observed').exists(): time.sleep(0.01)\n"
            + f"raise SystemExit({returncode})\n",
            _CHILD,
        ]
        try:
            if captured:
                result = run_captured(
                    command, cwd=root, env=dict(os.environ), timeout=5
                )
                assert result.returncode == returncode
            elif returncode:
                with pytest.raises(subprocess.CalledProcessError) as failure:
                    run_checked(command, cwd=root, env=dict(os.environ), timeout=5)
                assert failure.value.returncode == returncode
            else:
                run_checked(command, cwd=root, env=dict(os.environ), timeout=5)
            _assert_stopped(root)
        finally:
            _emergency_cleanup(root)
    assert not root.exists()


def test_group_permission_denied_falls_back_to_individual_signals(
    monkeypatch: MonkeyPatch,
) -> None:
    attempted: list[int] = []

    def deny_group(pid: int, sig: int) -> None:
        attempted.append(sig)
        raise PermissionError("group signalling denied")

    monkeypatch.setattr(os, "killpg", deny_group)
    with TemporaryDirectory(prefix="tradingdev-process-test-") as directory:
        root = Path(directory)
        try:
            with pytest.raises(subprocess.TimeoutExpired):
                run_checked(
                    [sys.executable, "-c", _SPAWN + "time.sleep(60)", _CHILD],
                    cwd=root,
                    env=dict(os.environ),
                    timeout=0.5,
                )
            assert signal.SIGINT in attempted
            _assert_stopped(root)
        finally:
            _emergency_cleanup(root)
    assert not root.exists()


def test_process_inspection_denied_prevents_launch(monkeypatch: MonkeyPatch) -> None:
    def deny_inspection(process: psutil.Process, recursive: bool = False) -> None:
        raise psutil.AccessDenied(process.pid)

    def reject_launch(*args: object, **kwargs: object) -> None:
        pytest.fail("A check was launched without access to track its children")

    monkeypatch.setattr(psutil.Process, "children", deny_inspection)
    monkeypatch.setattr(subprocess, "Popen", reject_launch)
    with TemporaryDirectory(prefix="tradingdev-process-test-") as directory:
        root = Path(directory)
        with pytest.raises(RuntimeError, match="inspection access.*before"):
            run_checked(
                [sys.executable, "-c", "raise SystemExit(0)"],
                cwd=root,
                env=dict(os.environ),
                timeout=1,
            )
    assert not root.exists()


@pytest.mark.parametrize("state", ["survivor", "inspection_denied"])
def test_unverified_termination_raises_typed_cleanup_error(
    monkeypatch: MonkeyPatch, state: str
) -> None:
    process = psutil.Process()
    monkeypatch.setattr(
        process_guard, "_observe", lambda _: state != "inspection_denied"
    )
    monkeypatch.setattr(process_guard, "_alive", lambda _: state == "survivor")
    monkeypatch.setattr(process_guard, "_signal_leader", lambda *_: None)
    monkeypatch.setattr(process, "send_signal", lambda _: None)
    with pytest.raises(
        ProcessCleanupError, match="Could not terminate|cleanup is unverified"
    ):
        process_guard.terminate_tree(process, wait_seconds=0)


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("failure_kind", ["completed", "timeout", "interrupt"])
def test_cleanup_failure_preserves_completion_timeout_or_interrupt_status(
    monkeypatch: MonkeyPatch, captured: bool, failure_kind: str
) -> None:
    real_terminate = process_guard.terminate_tree
    real_observe = process_guard._observe
    cleaned: list[psutil.Process | None] = []
    interrupted = False

    def observe(known: set[psutil.Process]) -> bool:
        nonlocal interrupted
        if (
            failure_kind == "interrupt"
            and not interrupted
            and any(process.pid != os.getpid() for process in known)
        ):
            interrupted = True
            raise KeyboardInterrupt
        return real_observe(known)

    def unverified(
        leader: psutil.Process | None,
        descendants: set[psutil.Process] | None = None,
    ) -> None:
        real_terminate(leader, descendants)
        cleaned.append(leader)
        raise ProcessCleanupError(
            "Injected cleanup uncertainty after stopping children"
        )

    monkeypatch.setattr(process_guard, "terminate_tree", unverified)
    monkeypatch.setattr(process_guard, "_observe", observe)
    with TemporaryDirectory(prefix="tradingdev-process-cleanup-test-") as directory:
        root = Path(directory)
        command = [
            sys.executable,
            "-c",
            "raise SystemExit(0)"
            if failure_kind == "completed"
            else "import time; time.sleep(60)",
        ]
        runner = run_captured if captured else run_checked
        with pytest.raises(ProcessCleanupError) as failure:
            runner(command, cwd=root, env=dict(os.environ), timeout=0.2)
        assert len(cleaned) == 1
        leader = cleaned[0]
        assert leader is None or not process_guard._alive(leader)
        assert failure.value.interrupted is (failure_kind == "interrupt")
        if failure_kind != "completed":
            expected = (
                KeyboardInterrupt
                if failure_kind == "interrupt"
                else subprocess.TimeoutExpired
            )
            assert isinstance(failure.value.__cause__, expected)
            assert "cleanup failed" in str(failure.value)
    assert not root.exists()


@pytest.mark.parametrize("returncode", [1, CLEANUP_UNVERIFIED_EXIT_CODE])
def test_checked_child_cleanup_protocol_is_distinct_from_regular_failure(
    returncode: int,
) -> None:
    with TemporaryDirectory(prefix="tradingdev-process-protocol-test-") as directory:
        root = Path(directory)
        expected = (
            ProcessCleanupError
            if returncode == CLEANUP_UNVERIFIED_EXIT_CODE
            else subprocess.CalledProcessError
        )
        with pytest.raises(expected):
            run_checked(
                [sys.executable, "-c", f"raise SystemExit({returncode})"],
                cwd=root,
                env=dict(os.environ),
                timeout=5,
            )
    assert not root.exists()


def test_timeout_does_not_hide_child_cleanup_failure_during_grace_period() -> None:
    with TemporaryDirectory(prefix="tradingdev-process-protocol-test-") as directory:
        root = Path(directory)
        code = (
            "import time\n"
            "try:\n    time.sleep(60)\n"
            "except KeyboardInterrupt:\n"
            f"    raise SystemExit({CLEANUP_UNVERIFIED_EXIT_CODE})\n"
        )
        with pytest.raises(ProcessCleanupError) as error:
            run_checked(
                [sys.executable, "-c", code],
                cwd=root,
                env=dict(os.environ),
                timeout=0.5,
            )
        assert isinstance(error.value.__cause__, subprocess.TimeoutExpired)
        assert error.value.code == "process_cleanup_unverified"
    assert not root.exists()
