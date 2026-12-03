"""Base classes to manage a Client's interaction with a running kernel"""

# Copyright (c) Jupyter Development Team.
# Distributed under the terms of the Modified BSD License.
import asyncio
import atexit
import threading
import time
import typing as t
from collections import deque
from queue import Empty
from threading import Condition, Event, RLock, Thread

import zmq
import zmq.asyncio
from jupyter_core.utils import ensure_async

from ._version import protocol_version_info
from .channelsabc import HBChannelABC
from .session import Session

# import ZMQError in top-level namespace, to avoid ugly attribute-error messages
# during garbage collection of threads at exit

# -----------------------------------------------------------------------------
# Constants and exceptions
# -----------------------------------------------------------------------------

major_protocol_version = protocol_version_info[0]

#: raised against waits and direct reads when the channels are stopped
_CHANNELS_STOPPED = "Channels have been stopped"
#: raised when a reply does not arrive within the requested timeout
_REPLY_TIMEOUT = "Timeout waiting for reply"


class InvalidPortNumber(Exception):  # noqa
    """An exception raised for an invalid port number."""

    pass


class HBChannel(Thread):
    """The heartbeat channel which monitors the kernel heartbeat.

    Note that the heartbeat channel is paused by default. As long as you start
    this channel, the kernel manager will ensure that it is paused and un-paused
    as appropriate.
    """

    session = None
    socket = None
    address = None
    _exiting = False

    time_to_dead: float = 1.0
    _running = None
    _pause = None
    _beating = None

    def __init__(
        self,
        context: zmq.Context | None = None,
        session: Session | None = None,
        address: t.Union[t.Tuple[str, int], str] = "",
    ) -> None:
        """Create the heartbeat monitor thread.

        Parameters
        ----------
        context : :class:`zmq.Context`
            The ZMQ context to use.
        session : :class:`session.Session`
            The session to use.
        address : zmq url
            Standard (ip, port) tuple that the kernel is listening on.
        """
        super().__init__()
        self.daemon = True

        self.context = context
        self.session = session
        if isinstance(address, tuple):
            if address[1] == 0:
                message = "The port number for a channel cannot be 0."
                raise InvalidPortNumber(message)
            address_str = "tcp://%s:%i" % address
        else:
            address_str = address
        self.address = address_str

        # running is False until `.start()` is called
        self._running = False
        self._exit = Event()
        # don't start paused
        self._pause = False
        self.poller = zmq.Poller()

    @staticmethod
    @atexit.register
    def _notice_exit() -> None:
        # Class definitions can be torn down during interpreter shutdown.
        # We only need to set _exiting flag if this hasn't happened.
        if HBChannel is not None:
            HBChannel._exiting = True

    def _create_socket(self) -> None:
        if self.socket is not None:
            # close previous socket, before opening a new one
            self.poller.unregister(self.socket)  # type:ignore[unreachable]
            self.socket.close()
        assert self.context is not None
        self.socket = self.context.socket(zmq.REQ)
        self.socket.linger = 1000
        assert self.address is not None
        self.socket.connect(self.address)

        self.poller.register(self.socket, zmq.POLLIN)

    async def _async_run(self) -> None:
        """The thread's main activity.  Call start() instead."""
        self._create_socket()
        self._running = True
        self._beating = True
        assert self.socket is not None

        while self._running:
            if self._pause:
                # just sleep, and skip the rest of the loop
                self._exit.wait(self.time_to_dead)
                continue

            since_last_heartbeat = 0.0
            # no need to catch EFSM here, because the previous event was
            # either a recv or connect, which cannot be followed by EFSM)
            await ensure_async(self.socket.send(b"ping"))
            request_time = time.time()
            # Wait until timeout
            self._exit.wait(self.time_to_dead)
            # poll(0) means return immediately (see http://api.zeromq.org/2-1:zmq-poll)
            self._beating = bool(self.poller.poll(0))
            if self._beating:
                # the poll above guarantees we have something to recv
                await ensure_async(self.socket.recv())
                continue
            elif self._running:
                # nothing was received within the time limit, signal heart failure
                since_last_heartbeat = time.time() - request_time
                self.call_handlers(since_last_heartbeat)
                # and close/reopen the socket, because the REQ/REP cycle has been broken
                self._create_socket()
                continue

    def run(self) -> None:
        """Run the heartbeat thread."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._async_run())
        finally:
            loop.close()

    def pause(self) -> None:
        """Pause the heartbeat."""
        self._pause = True

    def unpause(self) -> None:
        """Unpause the heartbeat."""
        self._pause = False

    def is_beating(self) -> bool:
        """Is the heartbeat running and responsive (and not paused)."""
        if self.is_alive() and not self._pause and self._beating:  # noqa
            return True
        else:
            return False

    def stop(self) -> None:
        """Stop the channel's event loop and join its thread."""
        self._running = False
        self._exit.set()
        self.join()
        self.close()

    def close(self) -> None:
        """Close the heartbeat thread."""
        if self.socket is not None:
            try:
                self.socket.close(linger=0)
            except Exception:
                pass
            self.socket = None

    def call_handlers(self, since_last_heartbeat: float) -> None:
        """This method is called in the ioloop thread when a message arrives.

        Subclasses should override this method to handle incoming messages.
        It is important to remember that this method is called in the thread
        so that some logic must be done to ensure that the application level
        handlers are called in the application thread.
        """
        pass


HBChannelABC.register(HBChannel)


class ZMQSocketChannel:
    """A ZMQ socket wrapper"""

    def __init__(self, socket: zmq.Socket, session: Session, loop: t.Any = None) -> None:
        """Create a channel.

        Parameters
        ----------
        socket : :class:`zmq.Socket`
            The ZMQ socket to use.
        session : :class:`session.Session`
            The session to use.
        loop
            Unused here, for other implementations
        """
        super().__init__()

        self.socket: zmq.Socket | None = socket
        self.session = session

    def _recv(self, **kwargs: t.Any) -> t.Dict[str, t.Any]:
        assert self.socket is not None
        msg = self.socket.recv_multipart(**kwargs)
        _ident, smsg = self.session.feed_identities(msg)
        return self.session.deserialize(smsg)

    def get_msg(self, timeout: float | None = None) -> t.Dict[str, t.Any]:
        """Gets a message if there is one that is ready."""
        assert self.socket is not None
        timeout_ms = None if timeout is None else int(timeout * 1000)  # seconds to ms
        ready = self.socket.poll(timeout_ms)
        if ready:
            res = self._recv()
            return res
        else:
            raise Empty

    def get_msgs(self) -> t.List[t.Dict[str, t.Any]]:
        """Get all messages that are currently ready."""
        msgs = []
        while True:
            try:
                msgs.append(self.get_msg())
            except Empty:
                break
        return msgs

    def msg_ready(self) -> bool:
        """Is there a message that has been received?"""
        assert self.socket is not None
        return bool(self.socket.poll(timeout=0))

    def close(self) -> None:
        """Close the socket channel."""
        if self.socket is not None:
            try:
                self.socket.close(linger=0)
            except Exception:
                pass
            self.socket = None

    stop = close

    def is_alive(self) -> bool:
        """Test whether the channel is alive."""
        return self.socket is not None

    def send(self, msg: t.Dict[str, t.Any]) -> None:
        """Pass a message to the ZMQ socket to send"""
        assert self.socket is not None
        self.session.send(self.socket, msg)

    def start(self) -> None:
        """Start the socket channel."""
        pass


class AsyncZMQSocketChannel(ZMQSocketChannel):
    """A ZMQ socket in an async API"""

    socket: zmq.asyncio.Socket

    def __init__(self, socket: zmq.asyncio.Socket, session: Session, loop: t.Any = None) -> None:
        """Create a channel.

        Parameters
        ----------
        socket : :class:`zmq.asyncio.Socket`
            The ZMQ socket to use.
        session : :class:`session.Session`
            The session to use.
        loop
            Unused here, for other implementations
        """
        if not isinstance(socket, zmq.asyncio.Socket):
            msg = "Socket must be asyncio"  # type:ignore[unreachable]
            raise ValueError(msg)
        super().__init__(socket, session)

    async def _recv(self, **kwargs: t.Any) -> t.Dict[str, t.Any]:  # type:ignore[override]
        assert self.socket is not None
        msg = await self.socket.recv_multipart(**kwargs)
        _, smsg = self.session.feed_identities(msg)
        return self.session.deserialize(smsg)

    async def get_msg(  # type:ignore[override]
        self, timeout: float | None = None
    ) -> t.Dict[str, t.Any]:
        """Gets a message if there is one that is ready."""
        assert self.socket is not None
        timeout_ms = None if timeout is None else int(timeout * 1000)  # seconds to ms
        ready = await self.socket.poll(timeout_ms)
        if ready:
            res = await self._recv()
            return res
        else:
            raise Empty

    async def get_msgs(self) -> t.List[t.Dict[str, t.Any]]:  # type:ignore[override]
        """Get all messages that are currently ready."""
        msgs = []
        while True:
            try:
                msgs.append(await self.get_msg())
            except Empty:
                break
        return msgs

    async def msg_ready(self) -> bool:  # type:ignore[override]
        """Is there a message that has been received?"""
        assert self.socket is not None
        return bool(await self.socket.poll(timeout=0))


class ReplyRoutingZMQSocketChannel(ZMQSocketChannel):
    """A blocking ZMQ channel that routes replies to registered waiters.

    Messages received on the channel fall into one of two groups:

    * replies whose ``parent_header.msg_id`` matches a request currently
      waiting with :meth:`get_reply` are handed directly to that waiter,
      exactly once;
    * every other message is appended to an ordered, directly readable
      queue consumed by :meth:`get_msg`, :meth:`get_msgs` and observed by
      :meth:`msg_ready`.

    A single dedicated pump thread performs every socket read, so the ZMQ
    socket is never touched concurrently. A reply that arrives after its
    waiter has already timed out is not lost: it is delivered to the
    direct-read queue instead.
    """

    #: maximum length of a single socket poll, so stop() cannot be
    #: held up indefinitely by an unlimited wait
    _poll_granularity = 0.1

    def __init__(self, socket: zmq.Socket, session: Session, loop: t.Any = None) -> None:
        super().__init__(socket, session, loop)
        # messages not claimed by a reply waiter, in channel arrival order
        self._unclaimed: t.Deque[t.Dict[str, t.Any]] = deque()
        # msg_id -> holder dict for outstanding reply waits
        self._reply_waiters: t.Dict[str, t.Dict[str, t.Any]] = {}
        self._lock = RLock()
        self._condition = Condition(self._lock)
        # set to ask the pump to drain everything the socket has ready now
        self._drain_requested = False
        self._drain_finished = False
        self._stopping = False
        self._pump_thread: Thread | None = None

    def start(self) -> None:
        """Start the pump thread, resetting any state left by a previous run."""
        with self._condition:
            self._unclaimed.clear()
            self._fail_waiters_locked(RuntimeError(_CHANNELS_STOPPED))
            self._reply_waiters.clear()
            self._drain_requested = False
            self._drain_finished = False
            self._stopping = False
            if self._pump_thread is None and self.socket is not None:
                self._pump_thread = Thread(
                    target=self._pump_loop, name="ReplyRoutingChannel", daemon=True
                )
                self._pump_thread.start()
            self._condition.notify_all()

    def _fail_waiters_locked(self, exc: BaseException) -> None:
        for holder in self._reply_waiters.values():
            holder["error"] = exc
            holder["event"].set()

    def _pump_loop(self) -> None:
        """Own every socket read and route each message to a waiter or queue."""
        try:
            while True:
                with self._lock:
                    if self._stopping or self.socket is None:
                        return
                    socket = self.socket
                    immediate = self._drain_requested
                ready = socket.poll(0 if immediate else int(self._poll_granularity * 1000))
                if ready:
                    msg = self._recv()
                    with self._condition:
                        self._route_locked(msg)
                        self._condition.notify_all()
                    continue
                if immediate:
                    with self._condition:
                        self._drain_requested = False
                        self._drain_finished = True
                        self._condition.notify_all()
        finally:
            # a natural exit (socket gone) must clear the reference so a later
            # start() spawns a fresh pump instead of reusing a dead thread
            with self._lock:
                if self._pump_thread is threading.current_thread():
                    self._pump_thread = None

    def close(self) -> None:
        """Close the socket and unblock every pending waiter or direct read."""
        with self._lock:
            if self._stopping:
                return
            self._stopping = True
            pump = self._pump_thread
        # the pump polls with a bounded granularity, so this joins quickly
        if pump is not None and pump.is_alive() and pump is not threading.current_thread():
            pump.join(self._poll_granularity * 2 + 1)
        with self._condition:
            self._fail_waiters_locked(RuntimeError(_CHANNELS_STOPPED))
            self._reply_waiters.clear()
            self._condition.notify_all()
            if self.socket is not None:
                super().close()
            self._pump_thread = None

    stop = close

    def _route_locked(self, msg: t.Dict[str, t.Any]) -> None:
        """Deliver one message to its waiter or the direct-read queue."""
        msg_id = msg["parent_header"].get("msg_id")
        holder = self._reply_waiters.pop(msg_id, None) if msg_id is not None else None
        if holder is None:
            self._unclaimed.append(msg)
        else:
            holder["reply"] = msg
            holder["event"].set()

    def get_msg(self, timeout: float | None = None) -> t.Dict[str, t.Any]:
        """Get the next message not claimed by a reply waiter.

        Raises :exc:`queue.Empty` if no such message is available within
        ``timeout`` seconds.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while not self._unclaimed:
                if self._stopping:
                    raise RuntimeError(_CHANNELS_STOPPED)
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise Empty
                self._condition.wait(None if remaining is None else max(remaining, 0))
            return self._unclaimed.popleft()

    def get_msgs(self) -> t.List[t.Dict[str, t.Any]]:
        """Get all messages currently available for direct reading."""
        with self._condition:
            msgs = []
            while self._unclaimed:
                msgs.append(self._unclaimed.popleft())
            if self._stopping:
                return msgs
            # ask the pump to flush whatever the socket has ready right now
            self._drain_requested = True
            self._drain_finished = False
            self._condition.wait_for(lambda: self._drain_finished or self._stopping, 1.0)
            while self._unclaimed:
                msgs.append(self._unclaimed.popleft())
            return msgs

    def msg_ready(self) -> bool:
        """Whether a direct reader can get a message without blocking.

        Messages already on the socket are routed into the direct-read queue
        first, so this reflects the full directly readable range without
        consuming anything.
        """
        with self._condition:
            if self._unclaimed:
                return True
            if self._stopping:
                return False
            self._drain_requested = True
            self._drain_finished = False
            self._condition.wait_for(lambda: self._drain_finished or self._stopping, 1.0)
            return bool(self._unclaimed)

    def get_reply(self, msg_id: str, timeout: float | None = None) -> t.Dict[str, t.Any]:
        """Wait for the reply whose parent header carries ``msg_id``.

        The wait owns the matching reply until it returns; other readers
        cannot see it. The timeout is measured from the start of the wait and
        is not reset by messages belonging to other requests. A timeout
        raises :exc:`TimeoutError`; any later reply for this request is left
        for direct reading.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            # a reply may already have been buffered before registration
            for i, msg in enumerate(self._unclaimed):
                if msg["parent_header"].get("msg_id") == msg_id:
                    del self._unclaimed[i]
                    return msg
            if self._stopping:
                raise RuntimeError(_CHANNELS_STOPPED)
            holder: t.Dict[str, t.Any] = {"event": Event(), "reply": None, "error": None}
            self._reply_waiters[msg_id] = holder

        try:
            while True:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                if holder["event"].wait(remaining):
                    if holder["error"] is not None:
                        raise holder["error"]
                    if holder["reply"] is not None:
                        return holder["reply"]
                    # spurious wakeup: loop again
                    continue
                with self._condition:
                    if holder["error"] is not None:
                        raise holder["error"]
                    if holder["reply"] is not None:
                        return holder["reply"]
                    if self._stopping:
                        raise RuntimeError(_CHANNELS_STOPPED)
                    # no event and the full timeout elapsed: give up the claim
                    self._reply_waiters.pop(msg_id, None)
                    raise TimeoutError(_REPLY_TIMEOUT)
        except BaseException:
            with self._condition:
                self._reply_waiters.pop(msg_id, None)
                if holder["reply"] is not None:
                    # routed between the final check and this cleanup
                    self._unclaimed.appendleft(holder["reply"])
            raise


class AsyncReplyRoutingZMQSocketChannel(AsyncZMQSocketChannel):
    """An async ZMQ channel that routes replies to registered waiters.

    A single background pump task performs every socket read; each message
    either resolves the future of the matching reply waiter or is appended to
    the ordered direct-read queue used by :meth:`get_msg`,
    :meth:`get_msgs` and :meth:`msg_ready`. No other coroutine reads from the
    ZMQ socket, so concurrent waits and direct reads never race on it.
    """

    #: maximum length of one pump poll, so drain/stop requests are noticed
    _poll_granularity = 0.1

    def __init__(self, socket: zmq.asyncio.Socket, session: Session, loop: t.Any = None) -> None:
        super().__init__(socket, session, loop)
        # messages not claimed by a reply waiter, in channel arrival order
        self._unclaimed: t.Deque[t.Dict[str, t.Any]] = deque()
        # msg_id -> Future for outstanding reply waits
        self._reply_waiters: t.Dict[str, asyncio.Future[t.Any]] = {}
        self._condition = asyncio.Condition()
        # set to ask the pump to flush whatever the socket has ready now
        self._drain_requested = False
        self._drain_finished = False
        self._pump_task: asyncio.Task | None = None
        self._start_task: asyncio.Task | None = None
        self._stopping = False

    def start(self) -> None:
        """Start the channel and its pump, resetting previous run state.

        If an event loop is already running the pump task is scheduled on it;
        otherwise the pump is created lazily by the first coroutine that uses
        the channel, always on that coroutine's loop.
        """

        async def _start() -> None:
            async with self._condition:
                self._unclaimed.clear()
                self._fail_waiters_locked(RuntimeError(_CHANNELS_STOPPED))
                self._reply_waiters.clear()
                self._drain_requested = False
                self._drain_finished = False
                self._stopping = False
                await self._ensure_pump_locked()
                self._condition.notify_all()

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # no loop yet: reset what can be reset synchronously and leave
            # pump creation to the first coroutine entry point
            self._unclaimed.clear()
            self._reply_waiters.clear()
            self._drain_requested = False
            self._drain_finished = False
            self._stopping = False
            return
        # keep a reference so the fire-and-forget reset task is not GC'd
        self._start_task = asyncio.ensure_future(_start())
        self._start_task.add_done_callback(lambda _: setattr(self, "_start_task", None))

    async def _ensure_pump_locked(self) -> None:
        """Create the pump task if this run does not have one yet."""
        # the declared socket type is non-optional, but close() sets it None
        if (
            self._pump_task is None
            and self.socket is not None  # type:ignore[redundant-expr]
            and not self._stopping
        ):
            self._pump_task = asyncio.ensure_future(self._pump_loop())

    def _fail_waiters_locked(self, exc: BaseException) -> None:
        for future in self._reply_waiters.values():
            if not future.done():
                future.set_exception(exc)

    async def _pump_loop(self) -> None:
        """Read every incoming message and route it to a waiter or the queue."""
        try:
            while True:
                async with self._condition:
                    # the declared socket type is non-optional, but close()
                    # sets it None while this task is being torn down
                    if self.socket is None or self._stopping:  # type:ignore[redundant-expr]
                        return
                    socket = self.socket
                    immediate = self._drain_requested
                ready = await socket.poll(0 if immediate else self._poll_granularity)
                if ready:
                    msg = await self._recv()
                    async with self._condition:
                        self._route_locked(msg)
                        self._condition.notify_all()
                    continue
                if immediate:
                    async with self._condition:
                        self._drain_requested = False
                        self._drain_finished = True
                        self._condition.notify_all()
        except (asyncio.CancelledError, zmq.ZMQError):
            # socket closed while waiting: close() handles the wakeups
            return
        finally:
            # a natural exit must clear the reference so a later start()
            # schedules a fresh pump instead of reusing a finished task;
            # tolerate teardown when no loop is running anymore
            try:
                current = asyncio.current_task()
            except RuntimeError:
                current = None
            if current is not None:
                try:
                    async with self._condition:
                        if self._pump_task is current:
                            self._pump_task = None
                except (RuntimeError, asyncio.CancelledError):
                    pass

    def _route_locked(self, msg: t.Dict[str, t.Any]) -> None:
        msg_id = msg["parent_header"].get("msg_id")
        future = self._reply_waiters.pop(msg_id, None) if msg_id is not None else None
        if future is not None and not future.done():
            future.set_result(msg)
        else:
            self._unclaimed.append(msg)

    async def _request_drain(self) -> None:
        """Ask the pump to flush everything currently sitting on the socket."""
        async with self._condition:
            if self._stopping or self.socket is None:
                return
            await self._ensure_pump_locked()
            self._drain_requested = True
            self._drain_finished = False
            await self._condition.wait_for(lambda: self._drain_finished or self._stopping)

    async def get_msg(self, timeout: float | None = None) -> t.Dict[str, t.Any]:  # type:ignore[override]
        """Get the next message not claimed by a reply waiter.

        Raises :exc:`queue.Empty` if no such message is available within
        ``timeout`` seconds.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        async with self._condition:
            while not self._unclaimed:
                if self._stopping or self.socket is None:
                    raise RuntimeError(_CHANNELS_STOPPED)
                await self._ensure_pump_locked()
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise Empty
                try:
                    await asyncio.wait_for(
                        self._condition.wait(),
                        timeout=None if remaining is None else max(remaining, 0),
                    )
                except TimeoutError:
                    raise Empty from None
            return self._unclaimed.popleft()

    async def get_msgs(self) -> t.List[t.Dict[str, t.Any]]:  # type:ignore[override]
        """Get all messages currently available for direct reading."""
        await self._request_drain()
        async with self._condition:
            msgs = []
            while self._unclaimed:
                msgs.append(self._unclaimed.popleft())
            return msgs

    async def msg_ready(self) -> bool:  # type:ignore[override]
        """Whether a direct reader can get a message without blocking.

        Messages already on the socket are routed into the direct-read queue
        first, so this reflects the full directly readable range without
        consuming anything.
        """
        await self._request_drain()
        async with self._condition:
            return bool(self._unclaimed)

    async def get_reply(self, msg_id: str, timeout: float | None = None) -> t.Dict[str, t.Any]:
        """Wait for the reply whose parent header carries ``msg_id``.

        The wait owns the matching reply until it returns; other readers
        cannot see it. The timeout is measured from the start of the wait and
        is not reset by messages belonging to other requests. A timeout
        raises :exc:`TimeoutError`; any later reply for this request is left
        for direct reading.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        async with self._condition:
            # a reply may already have been buffered before registration
            for i, msg in enumerate(self._unclaimed):
                if msg["parent_header"].get("msg_id") == msg_id:
                    del self._unclaimed[i]
                    return msg
            if self._stopping or self.socket is None:
                raise RuntimeError(_CHANNELS_STOPPED)
            await self._ensure_pump_locked()
            self._reply_waiters[msg_id] = future

        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            async with self._condition:
                was_pending = self._reply_waiters.pop(msg_id, None) is not None
                if future.done() and not future.cancelled():
                    # the reply landed in the gap before cleanup: keep it
                    # directly readable rather than dropping it
                    self._unclaimed.appendleft(future.result())
                elif was_pending and not future.done():
                    future.cancel()
            raise TimeoutError(_REPLY_TIMEOUT) from None
        except asyncio.CancelledError:
            async with self._condition:
                self._reply_waiters.pop(msg_id, None)
                if future.done() and not future.cancelled():
                    self._unclaimed.appendleft(future.result())
                elif not future.done():
                    future.cancel()
            raise

    async def aclose(self) -> None:
        """Asynchronous shutdown: cancel the pump and wake every waiter.

        This is the reliable path when the pump's event loop is running,
        since it waits for the pump task to actually finish.
        """
        pump = self._pump_task
        self._stopping = True
        if pump is not None and not pump.done():
            pump.cancel()
            try:
                await pump
            except (asyncio.CancelledError, zmq.ZMQError):
                pass
        async with self._condition:
            self._fail_waiters_locked(RuntimeError(_CHANNELS_STOPPED))
            self._reply_waiters.clear()
            self._drain_finished = True
            self._condition.notify_all()
            if self.socket is not None:
                super().close()
            self._pump_task = None

    def close(self) -> None:
        """Synchronous fallback for shutting the channel down.

        When called from a different thread than the pump's running loop,
        the full shutdown is scheduled on that loop and this call blocks
        until it finishes. When called on the loop thread itself (the loop
        cannot block on its own task), the shutdown is scheduled as a
        callback that runs as soon as the current coroutine yields. When the
        loop has already stopped, waiters are failed and the socket is closed
        directly. Outstanding waiters fail with :exc:`RuntimeError`.
        """
        self._stopping = True
        try:
            loop = self._pump_task.get_loop() if self._pump_task is not None else None
        except RuntimeError:
            loop = None

        async def _shutdown() -> None:
            pump = self._pump_task
            if pump is not None and not pump.done():
                pump.cancel()
                try:
                    await pump
                except (asyncio.CancelledError, zmq.ZMQError):
                    pass
            async with self._condition:
                self._fail_waiters_locked(RuntimeError(_CHANNELS_STOPPED))
                self._reply_waiters.clear()
                self._drain_finished = True
                self._condition.notify_all()
                # close the socket on this loop's thread after the pump is done
                super(AsyncReplyRoutingZMQSocketChannel, self).close()
                self._pump_task = None

        if loop is not None and loop.is_running():
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            on_same_thread = running_loop is loop
            shutdown_future = asyncio.run_coroutine_threadsafe(_shutdown(), loop)
            if not on_same_thread:
                try:
                    # block until the loop thread has finished the teardown
                    shutdown_future.result(5)
                    return
                except Exception:
                    # fall through to a direct best-effort close below
                    pass
            else:
                # same thread: the shutdown runs as soon as we yield; nothing
                # more can be done synchronously without a deadlock
                return
        if loop is not None and not loop.is_running():
            # the loop exists but is not running: fail the waiters directly
            for waiter in self._reply_waiters.values():
                if not waiter.done():
                    waiter.set_exception(RuntimeError(_CHANNELS_STOPPED))
            self._reply_waiters.clear()
        super().close()
        self._pump_task = None

    stop = close
