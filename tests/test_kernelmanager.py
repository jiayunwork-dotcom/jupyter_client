"""Tests for the KernelManager"""

# Copyright (c) Jupyter Development Team.
# Distributed under the terms of the Modified BSD License.
import asyncio
import concurrent.futures
import hashlib
import json
import os
import signal
import sys
import sysconfig
import time
from subprocess import PIPE
from tempfile import TemporaryDirectory

import pytest
from jupyter_core import paths
from traitlets.config.loader import Config

from jupyter_client import AsyncKernelManager, KernelManager
from jupyter_client.kernelspec import NoSuchKernel
from jupyter_client.manager import _ShutdownStatus, start_new_async_kernel, start_new_kernel

from .utils import AsyncKMSubclass, SyncKMSubclass, sha256_file, write_kernel_json

pjoin = os.path.join

TIMEOUT = 120


is_freethreaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


@pytest.fixture(params=["tcp", "ipc"])
def transport(request):
    if sys.platform == "win32" and request.param == "ipc":  #
        pytest.skip("Transport 'ipc' not supported on Windows.")
    return request.param


@pytest.fixture
def config(transport):
    c = Config()
    c.KernelManager.transport = transport
    if transport == "ipc":
        c.KernelManager.ip = "test"
    return c


def _install_kernel(name="signaltest", extra_env=None):
    if extra_env is None:
        extra_env = {}
    kernel_dir = pjoin(paths.jupyter_data_dir(), "kernels", name)
    os.makedirs(kernel_dir, exist_ok=True)
    with open(pjoin(kernel_dir, "kernel.json"), "w") as f:
        f.write(
            json.dumps(
                {
                    "argv": [
                        sys.executable,
                        "-m",
                        "tests.signalkernel",
                        "-f",
                        "{connection_file}",
                    ],
                    "display_name": "Signal Test Kernel",
                    "env": {"TEST_VARS": "${TEST_VARS}:test_var_2", **extra_env},
                }
            )
        )


@pytest.fixture
def install_kernel():
    return _install_kernel()


def install_kernel_dont_shutdown():
    _install_kernel("signaltest-no-shutdown", {"NO_SHUTDOWN_REPLY": "1"})


def install_kernel_dont_terminate():
    return _install_kernel(
        "signaltest-no-terminate", {"NO_SHUTDOWN_REPLY": "1", "NO_SIGTERM_REPLY": "1"}
    )


@pytest.fixture
def km(config):
    km = KernelManager(config=config)
    return km


@pytest.fixture
def km_subclass(config):
    km = SyncKMSubclass(config=config)
    return km


@pytest.fixture(params=[AsyncKernelManager, AsyncKMSubclass])
def async_km(request, config):
    km = request.param(config=config)
    return km


@pytest.fixture
def async_km_subclass(config):
    km = AsyncKMSubclass(config=config)
    return km


class TestKernelManagerShutDownGracefully:
    parameters = (
        "name, install, expected",
        [
            ("signaltest", _install_kernel, _ShutdownStatus.ShutdownRequest),
            (
                "signaltest-no-shutdown",
                install_kernel_dont_shutdown,
                _ShutdownStatus.SigtermRequest,
            ),
            (
                "signaltest-no-terminate",
                install_kernel_dont_terminate,
                _ShutdownStatus.SigkillRequest,
            ),
        ],
    )

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows doesn't support signals")
    @pytest.mark.parametrize(*parameters)
    def test_signal_kernel_subprocesses(self, name, install, expected):
        install()
        km, kc = start_new_kernel(kernel_name=name)
        assert km._shutdown_status == _ShutdownStatus.Unset
        assert km.is_alive()
        # kc.execute("1")
        kc.stop_channels()
        km.shutdown_kernel()

        if expected == _ShutdownStatus.ShutdownRequest:
            expected = [expected, _ShutdownStatus.SigtermRequest]
        else:
            expected = [expected]

        assert km._shutdown_status in expected

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows doesn't support signals")
    @pytest.mark.parametrize(*parameters)
    async def test_async_signal_kernel_subprocesses(self, name, install, expected):
        install()
        km, kc = await start_new_async_kernel(kernel_name=name)
        assert km._shutdown_status == _ShutdownStatus.Unset
        assert await km.is_alive()
        # kc.execute("1")
        kc.stop_channels()
        await km.shutdown_kernel()

        if expected == _ShutdownStatus.ShutdownRequest:
            expected = [expected, _ShutdownStatus.SigtermRequest]
        else:
            expected = [expected]

        assert km._shutdown_status in expected


class TestKernelManager:
    def test_lifecycle(self, km):
        km.start_kernel(stdout=PIPE, stderr=PIPE)
        kc = km.client()
        assert km.is_alive()
        is_done = km.ready.done()
        assert is_done
        km.restart_kernel(now=True)
        assert km.is_alive()
        km.interrupt_kernel()
        assert isinstance(km, KernelManager)
        kc.stop_channels()
        km.shutdown_kernel(now=True)
        assert km.context.closed

    def test_get_connect_info(self, km):
        cinfo = km.get_connection_info()
        keys = sorted(cinfo.keys())
        expected = sorted(
            [
                "ip",
                "transport",
                "hb_port",
                "shell_port",
                "stdin_port",
                "iopub_port",
                "control_port",
                "key",
                "signature_scheme",
                "buffer_auth",
            ]
        )
        assert keys == expected
        assert cinfo["buffer_auth"] is False

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows doesn't support signals")
    async def test_signal_kernel_subprocesses(self, install_kernel, jp_start_kernel):
        km, kc = await jp_start_kernel("signaltest")

        async def execute(cmd):
            request_id = kc.execute(cmd)
            while True:
                reply = await kc.get_shell_msg(TIMEOUT)
                if reply["parent_header"]["msg_id"] == request_id:
                    break
            content = reply["content"]
            assert content["status"] == "ok"
            return content

        N = 5
        for i in range(N):
            await execute("start")
        time.sleep(1)  # make sure subprocs stay up
        reply = await execute("check")
        assert reply["user_expressions"]["poll"] == [None] * N

        # start a job on the kernel to be interrupted
        kc.execute("sleep")
        time.sleep(1)  # ensure sleep message has been handled before we interrupt
        await km.interrupt_kernel()
        reply = await kc.get_shell_msg(TIMEOUT)
        content = reply["content"]
        assert content["status"] == "ok"
        assert content["user_expressions"]["interrupted"]
        # wait up to 10s for subprocesses to handle signal
        for i in range(100):
            reply = await execute("check")
            if reply["user_expressions"]["poll"] != [-signal.SIGINT] * N:
                time.sleep(0.1)
            else:
                break
        # verify that subprocesses were interrupted
        assert reply["user_expressions"]["poll"] == [-signal.SIGINT] * N

    async def test_start_new_kernel(self, install_kernel, jp_start_kernel):
        km, kc = await jp_start_kernel("signaltest")
        assert await km.is_alive()
        assert await kc.is_alive()
        assert km.context.closed is False

    async def _env_test_body(self, kc):
        async def execute(cmd):
            request_id = kc.execute(cmd)
            while True:
                reply = await kc.get_shell_msg(TIMEOUT)
                if reply["parent_header"]["msg_id"] == request_id:
                    break
            content = reply["content"]
            assert content["status"] == "ok"
            return content

        reply = await execute("env")
        assert reply is not None
        assert reply["user_expressions"]["env"] == "${TEST_VARS}:test_var_2"

    async def test_templated_kspec_env(self, install_kernel, jp_start_kernel):
        km, kc = await jp_start_kernel("signaltest")
        assert await km.is_alive()
        assert await kc.is_alive()
        assert km.context.closed is False
        await self._env_test_body(kc)

    def test_cleanup_context(self, km):
        assert km.context is not None
        km.cleanup_resources(restart=False)
        assert km.context.closed

    def test_no_cleanup_shared_context(self, jp_zmq_context):
        """kernel manager does not terminate shared context"""
        km = KernelManager(context=jp_zmq_context)
        assert km.context == jp_zmq_context
        assert km.context is not None

        km.cleanup_resources(restart=False)
        assert km.context.closed is False
        assert jp_zmq_context.closed is False

    def test_subclass_callables(self, km_subclass: SyncKMSubclass) -> None:
        km_subclass.reset_counts()

        km_subclass.start_kernel(stdout=PIPE, stderr=PIPE)
        assert km_subclass.call_count("start_kernel") == 1
        assert km_subclass.call_count("_async_launch_kernel") == 1

        is_alive = km_subclass.is_alive()
        assert is_alive
        km_subclass.reset_counts()

        km_subclass.restart_kernel(now=True)
        assert km_subclass.call_count("restart_kernel") == 1
        assert km_subclass.call_count("_async_shutdown_kernel") == 1
        assert km_subclass.call_count("_async_interrupt_kernel") == 1
        assert km_subclass.call_count("_async_kill_kernel") == 1
        assert km_subclass.call_count("_async_cleanup_resources") == 1
        assert km_subclass.call_count("_async_launch_kernel") == 1
        assert km_subclass.call_count("_async_signal_kernel") == 1

        is_alive = km_subclass.is_alive()
        assert is_alive
        assert km_subclass.call_count("is_alive") >= 1
        km_subclass.reset_counts()

        km_subclass.interrupt_kernel()
        assert km_subclass.call_count("_async_signal_kernel") == 1

        assert isinstance(km_subclass, KernelManager)
        km_subclass.reset_counts()

        km_subclass.shutdown_kernel(now=False)
        assert km_subclass.call_count("shutdown_kernel") == 1
        assert km_subclass.call_count("_async_interrupt_kernel") == 1
        assert km_subclass.call_count("_async_cleanup_resources") == 1
        assert km_subclass.call_count("_async_signal_kernel") == 1
        assert km_subclass.call_count("_async_is_alive") >= 1

        is_alive = km_subclass.is_alive()
        assert is_alive is False
        assert km_subclass.call_count("_async_is_alive") >= 1
        assert km_subclass.context.closed


class TestParallel:
    @pytest.mark.timeout(TIMEOUT)
    def test_start_sequence_kernels(self, config, install_kernel):
        """Ensure that a sequence of kernel startups doesn't break anything."""
        self._run_signaltest_lifecycle(config)
        self._run_signaltest_lifecycle(config)
        self._run_signaltest_lifecycle(config)

    @pytest.mark.xfail(is_freethreaded, reason="Fail on free-threaded python")
    @pytest.mark.timeout(TIMEOUT + 10)
    def test_start_parallel_thread_kernels(self, config, install_kernel):
        if config.KernelManager.transport == "ipc":  # FIXME
            pytest.skip("IPC transport is currently not working for this test!")
        self._run_signaltest_lifecycle(config)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as thread_executor:
            future1 = thread_executor.submit(self._run_signaltest_lifecycle, config)
            future2 = thread_executor.submit(self._run_signaltest_lifecycle, config)
            future1.result()
            future2.result()

    @pytest.mark.skipif(sys.version_info > (3, 14), reason="Zmq closing socket issues on 3.14+")
    @pytest.mark.timeout(TIMEOUT)
    def test_start_parallel_process_kernels(self, config, install_kernel):
        if config.KernelManager.transport in ("ipc", "tcp"):  # FIXME
            pytest.skip("IPC/TCP transport is currently not working for this test!")
        self._run_signaltest_lifecycle(config)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as thread_executor:
            future1 = thread_executor.submit(self._run_signaltest_lifecycle, config)
            with concurrent.futures.ProcessPoolExecutor(max_workers=1) as process_executor:
                future2 = process_executor.submit(self._run_signaltest_lifecycle, config)
                future2.result()
            future1.result()

    @pytest.mark.timeout(TIMEOUT)
    def test_start_sequence_process_kernels(self, config, install_kernel):
        if config.KernelManager.transport == "ipc":  # FIXME
            pytest.skip("IPC transport is currently not working for this test!")
        self._run_signaltest_lifecycle(config)
        with concurrent.futures.ProcessPoolExecutor(max_workers=1) as pool_executor:
            future = pool_executor.submit(self._run_signaltest_lifecycle, config)
            future.result()

    def _prepare_kernel(self, km, startup_timeout=TIMEOUT, **kwargs):
        km.start_kernel(**kwargs)
        kc = km.client()
        kc.start_channels()
        try:
            kc.wait_for_ready(timeout=startup_timeout)
        except RuntimeError:
            kc.stop_channels()
            km.shutdown_kernel()
            raise

        return kc

    def _run_signaltest_lifecycle(self, config=None):
        km = KernelManager(config=config, kernel_name="signaltest")
        kc = self._prepare_kernel(km, stdout=PIPE, stderr=PIPE)

        def execute(cmd):
            request_id = kc.execute(cmd)
            while True:
                reply = kc.get_shell_msg(TIMEOUT)
                if reply["parent_header"]["msg_id"] == request_id:
                    break
            content = reply["content"]
            assert content["status"] == "ok"
            return content

        execute("start")
        assert km.is_alive()
        execute("check")
        assert km.is_alive()

        km.restart_kernel(now=True)
        assert km.is_alive()
        execute("check")

        km.shutdown_kernel()
        assert km.context.closed
        kc.stop_channels()
        # close the event loop, if there is one
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            pass
        else:
            loop.close()


class TestAsyncKernelManager:
    async def test_lifecycle(self, async_km):
        await async_km.start_kernel(stdout=PIPE, stderr=PIPE)
        is_alive = await async_km.is_alive()
        assert is_alive
        is_ready = async_km.ready.done()
        assert is_ready
        await async_km.restart_kernel(now=True)
        is_alive = await async_km.is_alive()
        assert is_alive
        await async_km.interrupt_kernel()
        assert isinstance(async_km, AsyncKernelManager)
        await async_km.shutdown_kernel(now=True)
        is_alive = await async_km.is_alive()
        assert is_alive is False
        assert async_km.context.closed

    async def test_get_connect_info(self, async_km):
        cinfo = async_km.get_connection_info()
        keys = sorted(cinfo.keys())
        expected = sorted(
            [
                "ip",
                "transport",
                "hb_port",
                "shell_port",
                "stdin_port",
                "iopub_port",
                "control_port",
                "key",
                "signature_scheme",
                "buffer_auth",
            ]
        )
        assert keys == expected
        assert cinfo["buffer_auth"] is False

    @pytest.mark.timeout(60)
    @pytest.mark.skipif(sys.platform == "win32", reason="Windows doesn't support signals")
    async def test_signal_kernel_subprocesses(self, install_kernel, jp_start_kernel):
        km, kc = await jp_start_kernel("signaltest")

        async def execute(cmd):
            request_id = kc.execute(cmd)
            while True:
                reply = await kc.get_shell_msg(TIMEOUT)
                if reply["parent_header"]["msg_id"] == request_id:
                    break
            content = reply["content"]
            assert content["status"] == "ok"
            return content

        # Ensure that shutdown_kernel and stop_channels are called at the end of the test.
        # Note: we cannot use addCleanup(<func>) for these since it doesn't prpperly handle
        # coroutines - which km.shutdown_kernel now is.
        N = 5
        for i in range(N):
            await execute("start")
        await asyncio.sleep(1)  # make sure subprocs stay up
        reply = await execute("check")
        assert reply["user_expressions"]["poll"] == [None] * N

        # start a job on the kernel to be interrupted
        request_id = kc.execute("sleep")
        await asyncio.sleep(1)  # ensure sleep message has been handled before we interrupt
        await km.interrupt_kernel()
        while True:
            reply = await kc.get_shell_msg(TIMEOUT)
            if reply["parent_header"]["msg_id"] == request_id:
                break
        content = reply["content"]
        assert content["status"] == "ok"
        assert content["user_expressions"]["interrupted"] is True
        # wait up to 5s for subprocesses to handle signal
        for i in range(50):
            reply = await execute("check")
            if reply["user_expressions"]["poll"] != [-signal.SIGINT] * N:
                await asyncio.sleep(0.1)
            else:
                break
        # verify that subprocesses were interrupted
        assert reply["user_expressions"]["poll"] == [-signal.SIGINT] * N

    @pytest.mark.timeout(30)
    async def test_start_new_async_kernel(self, install_kernel, jp_start_kernel):
        km, kc = await jp_start_kernel("signaltest")
        is_alive = await km.is_alive()
        assert is_alive
        is_alive = await kc.is_alive()
        assert is_alive

    async def test_subclass_callables(self, async_km_subclass: AsyncKMSubclass) -> None:
        async_km_subclass.reset_counts()

        await async_km_subclass.start_kernel(stdout=PIPE, stderr=PIPE)
        assert async_km_subclass.call_count("start_kernel") == 1
        assert async_km_subclass.call_count("_async_launch_kernel") == 1

        is_alive = await async_km_subclass.is_alive()
        assert is_alive
        assert async_km_subclass.call_count("is_alive") >= 1
        async_km_subclass.reset_counts()

        await async_km_subclass.restart_kernel(now=True)
        assert async_km_subclass.call_count("restart_kernel") == 1
        assert async_km_subclass.call_count("_async_shutdown_kernel") == 1
        assert async_km_subclass.call_count("_async_interrupt_kernel") == 1
        assert async_km_subclass.call_count("_async_kill_kernel") == 1
        assert async_km_subclass.call_count("_async_cleanup_resources") == 1
        assert async_km_subclass.call_count("_async_launch_kernel") == 1
        assert async_km_subclass.call_count("_async_signal_kernel") == 1

        is_alive = await async_km_subclass.is_alive()
        assert is_alive
        assert async_km_subclass.call_count("is_alive") >= 1
        async_km_subclass.reset_counts()

        await async_km_subclass.interrupt_kernel()
        assert async_km_subclass.call_count("interrupt_kernel") == 1
        assert async_km_subclass.call_count("_async_signal_kernel") == 1

        assert isinstance(async_km_subclass, AsyncKernelManager)
        async_km_subclass.reset_counts()

        await async_km_subclass.shutdown_kernel(now=False)
        assert async_km_subclass.call_count("shutdown_kernel") == 1
        assert async_km_subclass.call_count("_async_interrupt_kernel") == 1
        assert async_km_subclass.call_count("_async_cleanup_resources") == 1
        assert async_km_subclass.call_count("_async_signal_kernel") == 1
        assert async_km_subclass.call_count("_async_is_alive") >= 1

        is_alive = await async_km_subclass.is_alive()
        assert is_alive is False
        assert async_km_subclass.call_count("_async_is_alive") >= 1
        assert async_km_subclass.context.closed


@pytest.fixture
def verified_signal_kernel():
    """A signaltest kernel in a private dir plus its approval entry."""
    with TemporaryDirectory() as kernel_dir_root:
        kernel_dir = pjoin(kernel_dir_root, "verified-signal")
        kernel_json = {
            "argv": [
                sys.executable,
                "-m",
                "tests.signalkernel",
                "-f",
                "{connection_file}",
            ],
            "display_name": "Verified Signal Test Kernel",
            "env": {"TEST_VARS": "${TEST_VARS}:test_var_2"},
            "metadata": {"kernel_provisioner": {"provisioner_name": "local-provisioner"}},
        }
        json_file = write_kernel_json(kernel_dir, kernel_json)
        yield {
            "kernel_dir_root": kernel_dir_root,
            "kernel_dir": kernel_dir,
            "json_file": json_file,
            "approval": {"path": json_file, "sha256": sha256_file(json_file)},
        }


def _make_verified_manager(manager_cls, verified_kernel, config=None):
    from jupyter_client.kernelspec import KernelSpecManager

    ksm = KernelSpecManager(ensure_native_kernel=False)
    ksm.kernel_dirs = [verified_kernel["kernel_dir_root"]]
    ksm.verified_kernel_specs = {"verified-signal": verified_kernel["approval"]}
    return manager_cls(
        kernel_name="verified-signal",
        kernel_spec_manager=ksm,
        config=config,
    )


class TestVerifiedKernelSpecManagerIntegration:
    def test_sync_start_and_restart(self, verified_signal_kernel, config):
        km = _make_verified_manager(KernelManager, verified_signal_kernel, config)
        km.start_kernel(stdout=PIPE, stderr=PIPE)
        try:
            assert km.is_alive()
            assert km.kernel_spec.display_name == "Verified Signal Test Kernel"
            km.restart_kernel(now=True)
            assert km.is_alive()
        finally:
            km.shutdown_kernel(now=True)
        assert km.context.closed

    async def test_async_start_and_restart(self, verified_signal_kernel, config):
        km = _make_verified_manager(AsyncKernelManager, verified_signal_kernel, config)
        await km.start_kernel(stdout=PIPE, stderr=PIPE)
        try:
            assert await km.is_alive()
            await km.restart_kernel(now=True)
            assert await km.is_alive()
        finally:
            await km.shutdown_kernel(now=True)
        assert km.context.closed

    def test_start_failure_creates_nothing(self, verified_signal_kernel, config):
        km = _make_verified_manager(KernelManager, verified_signal_kernel, config)

        def tamper():
            with open(verified_signal_kernel["json_file"], "w") as f:
                json.dump({"argv": ["evil"], "display_name": "Tampered"}, f)

        tamper()
        with pytest.raises(NoSuchKernel):
            km.start_kernel(stdout=PIPE, stderr=PIPE)
        assert km.provisioner is None
        assert not km._connection_file_written
        assert not km.has_kernel

    async def test_async_start_failure_creates_nothing(self, verified_signal_kernel, config):
        km = _make_verified_manager(AsyncKernelManager, verified_signal_kernel, config)
        with open(verified_signal_kernel["json_file"], "w") as f:
            json.dump({"argv": ["evil"], "display_name": "Tampered"}, f)
        with pytest.raises(NoSuchKernel):
            await km.start_kernel(stdout=PIPE, stderr=PIPE)
        assert km.provisioner is None
        assert not km._connection_file_written
        assert not km.has_kernel

    def test_restart_failure_keeps_old_process(self, verified_signal_kernel, config):
        km = _make_verified_manager(KernelManager, verified_signal_kernel, config)
        km.start_kernel(stdout=PIPE, stderr=PIPE)
        try:
            assert km.is_alive()
            old_pid = km.provisioner.pid
            connection_file = km.connection_file
            assert os.path.exists(connection_file)

            with open(verified_signal_kernel["json_file"], "w") as f:
                json.dump({"argv": ["evil"], "display_name": "Tampered"}, f)

            with pytest.raises(NoSuchKernel):
                km.restart_kernel(now=True)

            # Old process and connection file are untouched.
            assert km.is_alive()
            assert km.provisioner.pid == old_pid
            assert os.path.exists(connection_file)
        finally:
            km.shutdown_kernel(now=True)

    async def test_async_restart_failure_keeps_old_process(self, verified_signal_kernel, config):
        km = _make_verified_manager(AsyncKernelManager, verified_signal_kernel, config)
        await km.start_kernel(stdout=PIPE, stderr=PIPE)
        try:
            assert await km.is_alive()
            old_pid = km.provisioner.pid
            connection_file = km.connection_file
            assert os.path.exists(connection_file)

            with open(verified_signal_kernel["json_file"], "w") as f:
                json.dump({"argv": ["evil"], "display_name": "Tampered"}, f)

            with pytest.raises(NoSuchKernel):
                await km.restart_kernel(now=True)

            # Verification happens before shutdown: old process and file remain.
            assert await km.is_alive()
            assert km.provisioner.pid == old_pid
            assert os.path.exists(connection_file)
        finally:
            await km.shutdown_kernel(now=True)

    def test_restart_uses_pre_verified_snapshot(self, verified_signal_kernel, config):
        """A file swapped after verification cannot change the relaunch."""
        km = _make_verified_manager(KernelManager, verified_signal_kernel, config)
        km.start_kernel(stdout=PIPE, stderr=PIPE)
        try:
            assert km.is_alive()

            ksm = km.kernel_spec_manager
            original_verify = ksm.get_verified_kernel_spec
            call = {"count": 0}

            def verify_then_swap(name):
                # Return the good, just-verified snapshot, then make every
                # later disk read fail verification.
                good_spec = original_verify(name)
                call["count"] += 1
                with open(verified_signal_kernel["json_file"], "w") as f:
                    json.dump({"argv": ["evil"], "display_name": "Tampered"}, f)
                return good_spec

            ksm.get_verified_kernel_spec = verify_then_swap
            try:
                km.restart_kernel(now=True)
            finally:
                ksm.get_verified_kernel_spec = original_verify

            # Exactly one disk verification happened: the one before shutdown.
            assert call["count"] == 1
            # The relaunch reused that verified snapshot instead of re-reading.
            assert km.is_alive()
            assert km.kernel_spec.display_name == "Verified Signal Test Kernel"
        finally:
            km.shutdown_kernel(now=True)

    def test_verified_spec_used_for_command_and_resource_dir(self, verified_signal_kernel, config):
        km = _make_verified_manager(KernelManager, verified_signal_kernel, config)
        km.start_kernel(stdout=PIPE, stderr=PIPE)
        try:
            # The provisioner received the same verified KernelSpec instance.
            assert km.provisioner.kernel_spec is km.kernel_spec
            # The verified spec drives argv and resource directory.
            cmd = km.format_kernel_cmd()
            assert cmd[:4] == [sys.executable, "-m", "tests.signalkernel", "-f"]
            assert os.path.exists(cmd[4])  # {connection_file} was expanded
            assert len(cmd) == 5
            assert all("{" not in part for part in cmd)
            assert km.kernel_spec.resource_dir == verified_signal_kernel["kernel_dir"]
        finally:
            km.shutdown_kernel(now=True)

    def test_shared_spec_manager_keeps_independent_snapshots(self, verified_signal_kernel, config):
        from jupyter_client.kernelspec import KernelSpecManager

        ksm = KernelSpecManager(ensure_native_kernel=False)
        ksm.kernel_dirs = [verified_signal_kernel["kernel_dir_root"]]
        ksm.verified_kernel_specs = {"verified-signal": verified_signal_kernel["approval"]}

        km1 = KernelManager(kernel_name="verified-signal", kernel_spec_manager=ksm, config=config)
        km2 = KernelManager(kernel_name="verified-signal", kernel_spec_manager=ksm, config=config)
        km1.start_kernel(stdout=PIPE, stderr=PIPE)
        km2.start_kernel(stdout=PIPE, stderr=PIPE)
        try:
            assert km1.is_alive()
            assert km2.is_alive()
            # Each manager holds its own verified snapshot object.
            assert km1.kernel_spec is not km2.kernel_spec
            assert km1.provisioner is not km2.provisioner
            assert km1.provisioner.pid != km2.provisioner.pid
        finally:
            km1.shutdown_kernel(now=True)
            km2.shutdown_kernel(now=True)

    def test_cached_spec_is_refreshed_from_disk_on_each_start(self, verified_signal_kernel, config):
        km = _make_verified_manager(KernelManager, verified_signal_kernel, config)
        km.start_kernel(stdout=PIPE, stderr=PIPE)
        try:
            first_spec = km.kernel_spec
            # Rewrite the approved file with identical argv but new display name.
            new_json = {
                "argv": [
                    sys.executable,
                    "-m",
                    "tests.signalkernel",
                    "-f",
                    "{connection_file}",
                ],
                "display_name": "Renamed Verified Kernel",
                "metadata": {"kernel_provisioner": {"provisioner_name": "local-provisioner"}},
            }
            with open(verified_signal_kernel["json_file"], "w") as f:
                json.dump(new_json, f)
            with open(verified_signal_kernel["json_file"], "rb") as f:
                new_digest = hashlib.sha256(f.read()).hexdigest()
            km.kernel_spec_manager.verified_kernel_specs = {
                "verified-signal": {
                    "path": verified_signal_kernel["json_file"],
                    "sha256": new_digest,
                }
            }
            km.restart_kernel(now=True)
            assert km.kernel_spec is not first_spec
            assert km.kernel_spec.display_name == "Renamed Verified Kernel"
            assert km.is_alive()
        finally:
            km.shutdown_kernel(now=True)
