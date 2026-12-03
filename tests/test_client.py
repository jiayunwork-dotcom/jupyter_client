"""Tests for the KernelClient"""

# Copyright (c) Jupyter Development Team.
# Distributed under the terms of the Modified BSD License.
import asyncio
import os
import time
from contextlib import contextmanager, suppress
from queue import Empty
from threading import Event, Thread
from unittest import TestCase

import pytest
from IPython.utils.capture import capture_output
from traitlets import DottedObjectName, Type

from jupyter_client.client import validate_string_dict
from jupyter_client.kernelspec import KernelSpecManager, NoSuchKernel
from jupyter_client.manager import (
    KernelManager,
    start_new_async_kernel,
    start_new_kernel,
)
from jupyter_client.threaded import ThreadedKernelClient, ThreadedZMQSocketChannel

TIMEOUT = 60

pjoin = os.path.join


def assert_poll(condition, message, timeout=TIMEOUT, interval=0.05):
    """Wait until condition() is truthful or raise AssertionError."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(interval)
    raise AssertionError(message)


async def async_poll(condition, message, timeout=TIMEOUT, interval=0.05):
    """Async counterpart of assert_poll for awaitable conditions."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = condition()
        if asyncio.iscoroutine(result):
            result = await result
        if result:
            return
        await asyncio.sleep(interval)
    raise AssertionError(message)


@contextmanager
def shared_event_loop():
    """Run blocking-client coroutines on one loop, avoiding one loop per
    worker thread (run_sync would otherwise create and leave such loops)."""
    loop = asyncio.new_event_loop()
    thread = Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        loop.close()


class TestKernelClient(TestCase):
    def setUp(self):
        try:
            KernelSpecManager().get_kernel_spec("echo")
        except NoSuchKernel:
            pytest.skip()
        self.km, self.kc = start_new_kernel(kernel_name="echo")

    def tearDown(self):
        self.km.shutdown_kernel()
        self.kc.stop_channels()
        return super().tearDown()

    def test_execute_interactive(self):
        kc = self.kc

        with capture_output() as io:
            reply = kc.execute_interactive("print('hello')", timeout=TIMEOUT)
        assert "hello" in io.stdout
        assert reply["content"]["status"] == "ok"

    def _check_reply(self, reply_type, reply):
        self.assertIsInstance(reply, dict)
        self.assertEqual(reply["header"]["msg_type"], reply_type + "_reply")
        self.assertEqual(reply["parent_header"]["msg_type"], reply_type + "_request")

    def test_history(self):
        kc = self.kc
        msg_id = kc.history(session=0)
        self.assertIsInstance(msg_id, str)
        # Drain the first reply to avoid race condition
        kc._recv_reply(msg_id, timeout=TIMEOUT)
        # Now test the reply=True convenience path
        reply = kc.history(session=0, reply=True, timeout=TIMEOUT)
        self._check_reply("history", reply)

    def test_inspect(self):
        kc = self.kc
        msg_id = kc.inspect("who cares")
        self.assertIsInstance(msg_id, str)
        # Drain the first reply to avoid race condition
        kc._recv_reply(msg_id, timeout=TIMEOUT)
        # Now test the reply=True convenience path
        reply = kc.inspect("code", reply=True, timeout=TIMEOUT)
        self._check_reply("inspect", reply)

    def test_complete(self):
        kc = self.kc
        msg_id = kc.complete("who cares")
        self.assertIsInstance(msg_id, str)
        # Drain the first reply to avoid race condition
        kc._recv_reply(msg_id, timeout=TIMEOUT)
        # Now test the reply=True convenience path
        reply = kc.complete("code", reply=True, timeout=TIMEOUT)
        self._check_reply("complete", reply)

    def test_kernel_info(self):
        kc = self.kc
        msg_id = kc.kernel_info()
        self.assertIsInstance(msg_id, str)
        # Drain the first reply to avoid race condition
        kc._recv_reply(msg_id, timeout=TIMEOUT)
        # Now test the reply=True convenience path
        reply = kc.kernel_info(reply=True, timeout=TIMEOUT)
        self._check_reply("kernel_info", reply)

    def test_comm_info(self):
        kc = self.kc
        msg_id = kc.comm_info()
        self.assertIsInstance(msg_id, str)
        # Drain the first reply to avoid race condition
        kc._recv_reply(msg_id, timeout=TIMEOUT)
        # Now test the reply=True convenience path
        reply = kc.comm_info(reply=True, timeout=TIMEOUT)
        self._check_reply("comm_info", reply)

    def test_shutdown(self):
        kc = self.kc
        reply = kc.shutdown(reply=True, timeout=TIMEOUT)
        self._check_reply("shutdown", reply)

    def test_shutdown_id(self):
        kc = self.kc
        msg_id = kc.shutdown()
        self.assertIsInstance(msg_id, str)

    # ------------------------------------------------------------------
    # Mixed reply=True waits and direct shell/control reads
    # ------------------------------------------------------------------

    def _drain_shell(self):
        """Remove shell messages left by earlier tests on the shared kernel."""
        while True:
            try:
                self.kc.get_shell_msg(timeout=0.1)
            except Empty:
                return

    def _drain_control(self):
        while True:
            try:
                self.kc.get_control_msg(timeout=0.1)
            except Empty:
                return

    def _parent_ids(self, channel):
        return [msg["parent_header"]["msg_id"] for msg in channel.get_msgs()]

    def test_reply_wait_does_not_swallow_other_shell_msgs(self):
        # While one request's reply is awaited on a shared loop, another
        # request's reply stays directly readable in arrival order.
        kc = self.kc
        self._drain_shell()
        id_a = kc.complete("a")
        id_b = kc.complete("b")
        with shared_event_loop() as loop:
            reply_future = asyncio.run_coroutine_threadsafe(
                kc._async_recv_reply(id_b, timeout=TIMEOUT), loop
            )
            msg = kc.get_shell_msg(timeout=TIMEOUT)
            reply = reply_future.result(TIMEOUT)
        self.assertEqual(msg["parent_header"]["msg_id"], id_a)
        self.assertEqual(reply["parent_header"]["msg_id"], id_b)
        # the waiter's reply was delivered exactly once
        with self.assertRaises(Empty):
            kc.get_shell_msg(timeout=0.2)

    def test_concurrent_reply_waits_out_of_order_delivery(self):
        # Several requests wait at once; each reply is claimed by its own
        # waiter even if the kernel returns them in a different order.
        kc = self.kc
        self._drain_shell()
        ids = [kc.complete(kind) for kind in ("x", "y", "z")]
        with shared_event_loop() as loop:
            futures = [
                asyncio.run_coroutine_threadsafe(
                    kc._async_recv_reply(msg_id, timeout=TIMEOUT), loop
                )
                for msg_id in ids
            ]
            replies = [future.result(TIMEOUT) for future in futures]
        self.assertEqual(
            sorted(reply["parent_header"]["msg_type"] for reply in replies),
            ["complete_request"] * 3,
        )
        with self.assertRaises(Empty):
            kc.get_shell_msg(timeout=0.2)

    def test_direct_reads_preserve_channel_order(self):
        # Messages with no waiter are delivered to direct readers in the
        # order they were received on the channel.
        kc = self.kc
        self._drain_shell()
        ids = [kc.complete(code) for code in ("one", "two", "three")]
        received = []
        while len(received) < 3:
            received.append(kc.get_shell_msg(timeout=TIMEOUT)["parent_header"]["msg_id"])
        self.assertEqual(received, ids)

    def test_reply_timeout_leaves_late_reply_readable(self):
        # The reply is already buffered when the wait starts, then times out
        # immediately; the timed-out wait must not consume it, so it stays
        # available for direct reading.
        kc = self.kc
        self._drain_shell()
        msg_id = kc.complete("late")
        assert_poll(
            kc.shell_channel.msg_ready,
            "kernel never answered the request",
        )
        with self.assertRaises(TimeoutError):
            kc._recv_reply("different-msg-id", timeout=0.05)
        late = kc.get_shell_msg(timeout=TIMEOUT)
        self.assertEqual(late["parent_header"]["msg_id"], msg_id)
        with self.assertRaises(Empty):
            kc.get_shell_msg(timeout=0.2)

    def test_reply_timeout_without_reply_is_timeout_error(self):
        kc = self.kc
        self._drain_shell()
        with self.assertRaises(TimeoutError):
            kc._recv_reply("never-sent-msg-id", timeout=0.2)
        # direct reads still use queue.Empty, not TimeoutError
        with self.assertRaises(Empty):
            kc.get_shell_msg(timeout=0.2)

    def test_reply_timeout_not_reset_by_other_messages(self):
        # Other messages arriving while a reply is awaited must not restart
        # the reply timeout: the wait still fails after its original budget.
        kc = self.kc
        self._drain_shell()
        # keep producing unrelated replies from a background thread
        stop = Event()

        def chatter():
            while not stop.is_set():
                kc.complete("noise")
                stop.wait(0.02)

        thread = Thread(target=chatter, daemon=True)
        thread.start()
        try:
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                kc._recv_reply("never-sent-msg-id", timeout=0.5)
            elapsed = time.monotonic() - t0
            # well under what repeated 0.5s waits would take
            self.assertLess(elapsed, 1.0)
        finally:
            stop.set()
            thread.join(2)
            self._drain_shell()

    def test_msg_ready_does_not_consume(self):
        kc = self.kc
        self._drain_shell()
        self.assertFalse(kc.shell_channel.msg_ready())
        msg_id = kc.complete("ready")
        assert_poll(
            kc.shell_channel.msg_ready,
            "shell message never became ready",
        )
        # repeated checks must not take the message away
        self.assertTrue(kc.shell_channel.msg_ready())
        msg = kc.get_shell_msg(timeout=TIMEOUT)
        self.assertEqual(msg["parent_header"]["msg_id"], msg_id)
        self.assertFalse(kc.shell_channel.msg_ready())

    def test_get_msgs_returns_only_unclaimed_messages(self):
        kc = self.kc
        self._drain_shell()
        id_a = kc.complete("a")
        id_b = kc.complete("b")
        with shared_event_loop() as loop:
            reply_future = asyncio.run_coroutine_threadsafe(
                kc._async_recv_reply(id_b, timeout=TIMEOUT), loop
            )
            assert_poll(
                lambda: id_a in self._parent_ids(kc.shell_channel),
                "unclaimed message never readable via get_msgs",
            )
            reply = reply_future.result(TIMEOUT)
        self.assertEqual(reply["parent_header"]["msg_id"], id_b)
        self.assertEqual(self._parent_ids(kc.shell_channel), [])

    def test_control_reply_wait_and_direct_read(self):
        # shutdown(reply=True) claims the control reply, which cannot be
        # read again directly; a plain shutdown call returns its request id.
        kc = self.kc
        self._drain_control()
        id_waited = kc.shutdown(reply=True, timeout=TIMEOUT)["parent_header"]["msg_id"]
        self.assertIsInstance(id_waited, str)
        # the claimed reply cannot be read again
        with self.assertRaises(Empty):
            kc.get_control_msg(timeout=0.2)
        # a request sent without reply=True returns its id immediately
        id_plain = kc.shutdown()
        self.assertIsInstance(id_plain, str)
        self.assertNotEqual(id_waited, id_plain)

    def test_control_channel_routes_reply_and_direct_msg(self):
        # A control reply claimed by a waiter never reaches the direct-read
        # queue and msg_ready() does not report it.
        kc = self.kc
        self._drain_control()
        msg_id = kc.shutdown()
        reply = kc._recv_reply(msg_id, timeout=TIMEOUT, channel="control")
        self.assertEqual(reply["parent_header"]["msg_id"], msg_id)
        with self.assertRaises(Empty):
            kc.get_control_msg(timeout=0.2)
        self.assertFalse(kc.control_channel.msg_ready())


@pytest.fixture
def kc(jp_asyncio_loop):
    try:
        KernelSpecManager().get_kernel_spec("echo")
    except NoSuchKernel:
        pytest.skip()

    async def start():
        return await start_new_async_kernel(kernel_name="echo")

    km, kc = jp_asyncio_loop.run_until_complete(start())
    yield kc

    async def stop():
        await km.shutdown_kernel()

    jp_asyncio_loop.run_until_complete(stop())
    # no loop is running here, so the synchronous shutdown path is used
    kc.stop_channels()


class TestAsyncKernelClient:
    async def test_execute_interactive(self, kc):
        reply = await kc.execute_interactive("hello", timeout=TIMEOUT)
        assert reply["content"]["status"] == "ok"

    def _check_reply(self, reply_type, reply):
        assert isinstance(reply, dict)
        assert reply["header"]["msg_type"] == reply_type + "_reply"
        assert reply["parent_header"]["msg_type"] == reply_type + "_request"

    async def test_input_request(self, kc):
        def handle_stdin(msg):
            kc.input("test")

        reply = await kc.execute_interactive(
            "a = input()",
            stdin_hook=handle_stdin,
            timeout=TIMEOUT,
        )
        assert reply["content"]["status"] == "ok"

    async def test_output_hook(self, kc):
        called = False

        def output_hook(msg):
            nonlocal called
            if msg["header"]["msg_type"] == "stream":
                called = True

        reply = await kc.execute_interactive(
            "print('hello')", timeout=TIMEOUT, output_hook=output_hook
        )
        assert reply["content"]["status"] == "ok"
        assert called

    async def test_history(self, kc):
        msg_id = kc.history(session=0)
        assert isinstance(msg_id, str)
        # Drain the first reply to avoid race condition
        await kc._async_recv_reply(msg_id, timeout=TIMEOUT)
        # Now test the reply=True convenience path
        reply = await kc.history(session=0, reply=True, timeout=TIMEOUT)
        self._check_reply("history", reply)

    async def test_inspect(self, kc):
        msg_id = kc.inspect("who cares")
        assert isinstance(msg_id, str)
        # Drain the first reply to avoid race condition
        await kc._async_recv_reply(msg_id, timeout=TIMEOUT)
        # Now test the reply=True convenience path
        reply = await kc.inspect("code", reply=True, timeout=TIMEOUT)
        self._check_reply("inspect", reply)

    async def test_complete(self, kc):
        msg_id = kc.complete("who cares")
        assert isinstance(msg_id, str)
        # Drain the first reply to avoid race condition
        await kc._async_recv_reply(msg_id, timeout=TIMEOUT)
        # Now test the reply=True convenience path
        reply = await kc.complete("code", reply=True, timeout=TIMEOUT)
        self._check_reply("complete", reply)

    async def test_is_complete(self, kc):
        msg_id = kc.is_complete("who cares")
        assert isinstance(msg_id, str)
        # Drain the first reply to avoid race condition
        await kc._async_recv_reply(msg_id, timeout=TIMEOUT)
        # Now test the reply=True convenience path
        reply = await kc.is_complete("code", reply=True, timeout=TIMEOUT)
        self._check_reply("is_complete", reply)

    async def test_kernel_info(self, kc):
        msg_id = kc.kernel_info()
        assert isinstance(msg_id, str)
        # Drain the first reply to avoid race condition
        await kc._async_recv_reply(msg_id, timeout=TIMEOUT)
        # Now test the reply=True convenience path
        reply = await kc.kernel_info(reply=True, timeout=TIMEOUT)
        self._check_reply("kernel_info", reply)

    async def test_comm_info(self, kc):
        msg_id = kc.comm_info()
        assert isinstance(msg_id, str)
        # Drain the first reply to avoid race condition
        await kc._async_recv_reply(msg_id, timeout=TIMEOUT)
        # Now test the reply=True convenience path
        reply = await kc.comm_info(reply=True, timeout=TIMEOUT)
        self._check_reply("comm_info", reply)

    async def test_shutdown(self, kc):
        reply = await kc.shutdown(reply=True, timeout=TIMEOUT)
        self._check_reply("shutdown", reply)

    async def test_shutdown_id(self, kc):
        msg_id = kc.shutdown()
        assert isinstance(msg_id, str)

    # ------------------------------------------------------------------
    # Mixed reply=True waits and direct shell/control reads
    # ------------------------------------------------------------------

    async def _drain_shell(self, kc):
        """Remove shell messages left by earlier tests on the shared kernel."""
        while True:
            try:
                await kc.get_shell_msg(timeout=0.1)
            except Empty:
                return

    async def _drain_control(self, kc):
        while True:
            try:
                await kc.get_control_msg(timeout=0.1)
            except Empty:
                return

    async def _parent_ids(self, channel):
        return [msg["parent_header"]["msg_id"] for msg in await channel.get_msgs()]

    async def test_reply_wait_does_not_swallow_other_shell_msgs(self, kc):
        # A direct reader only sees messages that no waiter has claimed.
        # Both requests are sent before the wait registers, then the wait
        # claims b's reply while the direct reader gets a's.
        await self._drain_shell(kc)
        id_a = kc.complete("a")
        id_b = kc.complete("b")
        reply_b, msg_a = await asyncio.gather(
            kc._async_recv_reply(id_b, timeout=TIMEOUT),
            kc.get_shell_msg(timeout=TIMEOUT),
        )
        assert reply_b["parent_header"]["msg_id"] == id_b
        assert msg_a["parent_header"]["msg_id"] == id_a
        with pytest.raises(Empty):
            await kc.get_shell_msg(timeout=0.2)

    async def test_concurrent_reply_waits_out_of_order_delivery(self, kc):
        # Each concurrent wait owns its own reply and gets it exactly once.
        await self._drain_shell(kc)
        replies = await asyncio.gather(
            *[kc.complete(kind, reply=True, timeout=TIMEOUT) for kind in ("x", "y", "z")]
        )
        assert {r["header"]["msg_type"] for r in replies} == {"complete_reply"}
        with pytest.raises(Empty):
            await kc.get_shell_msg(timeout=0.2)

    async def test_direct_reads_preserve_channel_order(self, kc):
        await self._drain_shell(kc)
        ids = [kc.complete(code) for code in ("one", "two", "three")]
        received = []
        while len(received) < 3:
            msg = await kc.get_shell_msg(timeout=TIMEOUT)
            received.append(msg["parent_header"]["msg_id"])
        assert received == ids

    async def test_reply_timeout_leaves_late_reply_readable(self, kc):
        # The reply is already buffered when the wait starts, then times out
        # immediately; the timed-out wait must not consume it, so it stays
        # available for direct reading.
        await self._drain_shell(kc)
        msg_id = kc.complete("late")
        await async_poll(
            kc.shell_channel.msg_ready,
            "kernel never answered the request",
        )
        with pytest.raises(TimeoutError):
            await kc._async_recv_reply("different-msg-id", timeout=0.05)
        late = await kc.get_shell_msg(timeout=TIMEOUT)
        assert late["parent_header"]["msg_id"] == msg_id
        with pytest.raises(Empty):
            await kc.get_shell_msg(timeout=0.2)

    async def test_cancelled_wait_leaves_late_reply_readable(self, kc):
        # A wait cancelled before its reply arrives must not consume the
        # reply; once it arrives it remains directly readable.
        await self._drain_shell(kc)
        task = asyncio.ensure_future(kc._async_recv_reply("cancelled-msg-id", timeout=None))
        await asyncio.sleep(0.1)
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        msg_id = kc.complete("cancelled")
        late = await kc.get_shell_msg(timeout=TIMEOUT)
        assert late["parent_header"]["msg_id"] == msg_id
        with pytest.raises(Empty):
            await kc.get_shell_msg(timeout=0.2)

    async def test_reply_timeout_without_reply_is_timeout_error(self, kc):
        await self._drain_shell(kc)
        with pytest.raises(TimeoutError):
            await kc._async_recv_reply("never-sent-msg-id", timeout=0.2)
        with pytest.raises(Empty):
            await kc.get_shell_msg(timeout=0.2)

    async def test_reply_timeout_not_reset_by_other_messages(self, kc):
        # Unrelated messages arriving during the wait must not restart its
        # timeout; the wait still fails after the original budget.
        await self._drain_shell(kc)

        async def chatter():
            while True:
                kc.complete("noise")
                await asyncio.sleep(0.02)

        task = asyncio.ensure_future(chatter())
        try:
            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                await kc._async_recv_reply("never-sent-msg-id", timeout=0.5)
            assert time.monotonic() - t0 < 1.0
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await self._drain_shell(kc)

    async def test_msg_ready_does_not_consume(self, kc):
        await self._drain_shell(kc)
        assert await kc.shell_channel.msg_ready() is False
        msg_id = kc.complete("ready")
        await async_poll(
            kc.shell_channel.msg_ready,
            "shell message never became ready",
        )
        assert await kc.shell_channel.msg_ready() is True
        msg = await kc.get_shell_msg(timeout=TIMEOUT)
        assert msg["parent_header"]["msg_id"] == msg_id
        assert await kc.shell_channel.msg_ready() is False

    async def test_get_msgs_returns_only_unclaimed_messages(self, kc):
        await self._drain_shell(kc)
        id_a = kc.complete("a")
        id_b = kc.complete("b")
        reply_b_task = asyncio.ensure_future(kc._async_recv_reply(id_b, timeout=TIMEOUT))
        try:
            await async_poll(
                lambda: self._unclaimed_contains(kc.shell_channel, id_a),
                "unclaimed message never readable via get_msgs",
            )
        finally:
            reply_b = await reply_b_task
        assert reply_b["parent_header"]["msg_id"] == id_b
        assert await self._parent_ids(kc.shell_channel) == []

    async def _unclaimed_contains(self, channel, msg_id):
        return msg_id in await self._parent_ids(channel)

    async def test_control_reply_wait_and_direct_read(self, kc):
        # shutdown(reply=True) claims the control reply, which cannot be read
        # again directly; a plain shutdown call returns its request id.
        await self._drain_control(kc)
        id_waited = (await kc.shutdown(reply=True, timeout=TIMEOUT))["parent_header"]["msg_id"]
        assert isinstance(id_waited, str)
        with pytest.raises(Empty):
            await kc.get_control_msg(timeout=0.2)
        id_plain = kc.shutdown()
        assert isinstance(id_plain, str)
        assert id_waited != id_plain

    async def test_control_channel_routes_reply_and_direct_msg(self, kc):
        # A control reply claimed by a waiter never reaches the direct queue.
        await self._drain_control(kc)
        msg_id = kc.shutdown()
        reply = await kc._async_recv_reply(msg_id, timeout=TIMEOUT, channel="control")
        assert reply["parent_header"]["msg_id"] == msg_id
        with pytest.raises(Empty):
            await kc.get_control_msg(timeout=0.2)
        assert await kc.control_channel.msg_ready() is False


class ThreadedKernelManager(KernelManager):
    client_class = DottedObjectName("tests.test_client.CustomThreadedKernelClient")


class CustomThreadedZMQSocketChannel(ThreadedZMQSocketChannel):
    last_msg = None

    def __init__(self, *args, **kwargs):
        self.msg_recv = Event()
        super().__init__(*args, **kwargs)

    def call_handlers(self, msg):
        self.last_msg = msg
        self.msg_recv.set()


class CustomThreadedKernelClient(ThreadedKernelClient):
    iopub_channel_class = Type(CustomThreadedZMQSocketChannel)  # type:ignore[arg-type]
    shell_channel_class = Type(CustomThreadedZMQSocketChannel)  # type:ignore[arg-type]
    stdin_channel_class = Type(CustomThreadedZMQSocketChannel)  # type:ignore[arg-type]
    control_channel_class = Type(CustomThreadedZMQSocketChannel)  # type:ignore[arg-type]


class TestThreadedKernelClient(TestKernelClient):
    def setUp(self):
        try:
            KernelSpecManager().get_kernel_spec("echo")
        except NoSuchKernel:
            pytest.skip()
        self.km = km = ThreadedKernelManager(kernel_name="echo")
        km.start_kernel()
        self.kc = kc = km.client()
        kc.start_channels()

    def tearDown(self):
        self.km.shutdown_kernel()
        self.kc.stop_channels()

    def _check_reply(self, reply_type, reply):
        self.assertIsInstance(reply, dict)
        self.assertEqual(reply["header"]["msg_type"], reply_type + "_reply")
        self.assertEqual(reply["parent_header"]["msg_type"], reply_type + "_request")

    def test_execute_interactive(self):
        pytest.skip("Not supported")

    def test_history(self):
        kc = self.kc
        msg_id = kc.history(session=0)
        self.assertIsInstance(msg_id, str)
        kc.history(session=0)
        kc.shell_channel.msg_recv.wait()
        reply = kc.shell_channel.last_msg
        self._check_reply("history", reply)

    def test_inspect(self):
        kc = self.kc
        msg_id = kc.inspect("who cares")
        self.assertIsInstance(msg_id, str)
        kc.inspect("code")
        kc.shell_channel.msg_recv.wait()
        reply = kc.shell_channel.last_msg
        self._check_reply("inspect", reply)

    def test_complete(self):
        kc = self.kc
        msg_id = kc.complete("who cares")
        self.assertIsInstance(msg_id, str)
        kc.complete("code")
        kc.shell_channel.msg_recv.wait()
        reply = kc.shell_channel.last_msg
        self._check_reply("complete", reply)

    def test_kernel_info(self):
        kc = self.kc
        msg_id = kc.kernel_info()
        self.assertIsInstance(msg_id, str)
        kc.kernel_info()
        kc.shell_channel.msg_recv.wait()
        reply = kc.shell_channel.last_msg
        self._check_reply("kernel_info", reply)

    def test_comm_info(self):
        kc = self.kc
        msg_id = kc.comm_info()
        self.assertIsInstance(msg_id, str)
        kc.shell_channel.msg_recv.wait()
        reply = kc.shell_channel.last_msg
        self._check_reply("comm_info", reply)

    def test_shutdown(self):
        kc = self.kc
        kc.shutdown()
        kc.control_channel.msg_recv.wait()
        reply = kc.control_channel.last_msg
        self._check_reply("shutdown", reply)

    def test_shutdown_id(self):
        kc = self.kc
        msg_id = kc.shutdown()
        self.assertIsInstance(msg_id, str)


# Names of the reply-routing tests that the callback-based threaded client
# cannot exercise; its channels have no reply waiter/direct-queue split.
_THREADED_SKIP_TESTS = (
    "test_reply_wait_does_not_swallow_other_shell_msgs",
    "test_concurrent_reply_waits_out_of_order_delivery",
    "test_direct_reads_preserve_channel_order",
    "test_reply_timeout_leaves_late_reply_readable",
    "test_reply_timeout_not_reset_by_other_messages",
    "test_reply_timeout_without_reply_is_timeout_error",
    "test_msg_ready_does_not_consume",
    "test_get_msgs_returns_only_unclaimed_messages",
    "test_control_reply_wait_and_direct_read",
    "test_control_channel_routes_reply_and_direct_msg",
)


def _threaded_skip(_self):  # pragma: no cover - always skips
    pytest.skip("Threaded client does not route replies")


for _test_name in _THREADED_SKIP_TESTS:
    setattr(TestThreadedKernelClient, _test_name, _threaded_skip)


def test_stop_channels_unblocks_waits_and_restart_is_clean():
    """stop_channels() fails pending waits with RuntimeError and a later
    start_channels() begins with empty reply-wait and message state."""
    try:
        KernelSpecManager().get_kernel_spec("echo")
    except NoSuchKernel:
        pytest.skip()

    km, kc = start_new_kernel(kernel_name="echo")
    with shared_event_loop() as loop:
        try:
            # both calls block on an idle channel until stop_channels()
            direct = asyncio.run_coroutine_threadsafe(kc._async_get_shell_msg(timeout=None), loop)
            reply_wait = asyncio.run_coroutine_threadsafe(
                kc._async_recv_reply("never-sent-msg-id", timeout=None), loop
            )
            time.sleep(0.3)
            kc.stop_channels()
            for future in (direct, reply_wait):
                with pytest.raises(RuntimeError):
                    future.result(5)

            # restart from a completely empty state and work normally again
            kc.start_channels()
            kc.wait_for_ready(timeout=TIMEOUT)
            reply = kc.complete("again", reply=True, timeout=TIMEOUT)
            assert reply["parent_header"]["msg_type"] == "complete_request"
            with pytest.raises(Empty):
                kc.get_shell_msg(timeout=0.2)
        finally:
            kc.stop_channels()
            km.shutdown_kernel()


async def test_async_stop_channels_unblocks_waits(jp_asyncio_loop):
    try:
        KernelSpecManager().get_kernel_spec("echo")
    except NoSuchKernel:
        pytest.skip()

    km, kc = await start_new_async_kernel(kernel_name="echo")
    try:
        direct = asyncio.ensure_future(kc.get_shell_msg(timeout=None))
        reply_wait = asyncio.ensure_future(kc._async_recv_reply("never-sent-msg-id", timeout=None))
        await asyncio.sleep(0.3)
        await kc.stop_channels()
        for task in (direct, reply_wait):
            with pytest.raises(RuntimeError):
                await task

        kc.start_channels()
        await kc.wait_for_ready(timeout=TIMEOUT)
        reply = await kc.complete("again", reply=True, timeout=TIMEOUT)
        assert reply["parent_header"]["msg_type"] == "complete_request"
        with pytest.raises(Empty):
            await kc.get_shell_msg(timeout=0.2)
    finally:
        await kc.stop_channels()
        await km.shutdown_kernel()


def test_validate_string_dict():
    with pytest.raises(ValueError):
        validate_string_dict(dict(a=1))  # type:ignore
    with pytest.raises(ValueError):
        validate_string_dict({1: "a"})  # type:ignore
