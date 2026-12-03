.. _client_messages:

======================================
Reading shell and control channel mail
======================================

The ``BlockingKernelClient`` and ``AsyncKernelClient`` offer two ways to obtain
messages that arrive on the shell and control channels:

* **reply waits** - requests sent with ``reply=True``, such as
  ``kc.complete("x", reply=True, timeout=seconds)`` or
  ``kc.shutdown(reply=True, timeout=seconds)``, block (or await) until the
  matching reply is returned;
* **direct reads** - ``get_shell_msg(timeout=seconds)``,
  ``get_control_msg(timeout=seconds)`` and the channel-level
  ``get_msg()``/``get_msgs()`` methods return messages the caller collects
  itself.

The two styles can be mixed on the same client. Each channel keeps an ordered
queue of messages that no reply wait has claimed, together with a registry of
the outstanding reply waits keyed by the request's ``parent_header.msg_id``.

Ownership rules
===============

* A request sent with ``reply=True`` returns immediately with its request id
  when ``reply=False`` (the default); when ``reply=True`` the wait owns the
  reply whose ``parent_header.msg_id`` matches that request until the wait
  finishes. Other readers cannot see that reply.
* Several requests may wait for replies at the same time. Replies may come
  back out of order; every reply is handed to exactly one waiter, exactly
  once.
* Messages that have no waiter (including replies to requests sent without
  ``reply=True``) are delivered to direct readers in the order they were
  received on the channel. ``get_shell_msg``, ``get_control_msg``,
  ``channel.get_msg`` and ``channel.get_msgs`` only ever return such
  unclaimed messages.
* ``channel.msg_ready()`` reports the same directly readable range and never
  consumes a message: checking readiness leaves the message available for a
  subsequent ``get_msg``.
* A reply that has already been returned to a waiter can never be read again
  through the direct-read interface.

Timeouts and cancellation
=========================

* The timeout of a reply wait is measured from the moment the wait starts and
  is not reset when other messages arrive in the meantime. ``timeout=None``
  means wait indefinitely.
* An expired reply wait raises :class:`TimeoutError`. If the reply shows up
  afterwards (or had already arrived but the wait was cancelled before
  returning), it is not lost: the wait gives up its claim and the reply stays
  on the channel for direct reading.
* A direct read whose timeout expires raises :class:`queue.Empty`, never
  :class:`TimeoutError`.
* ``stop_channels()`` ends every reply wait and every blocked direct read on
  that client with :class:`RuntimeError`. The following
  ``start_channels()`` creates fresh channels with empty waiter and message
  state.

The IOPub and stdin channels, plus message signature verification, are
unaffected: they continue to use the plain socket channels and their existing
``get_msg``/``msg_ready`` behavior.

Examples
========

Waiting for one reply while collecting another. Routing is by message id, so
it does not matter which request is registered first::

    kc: BlockingKernelClient
    from threading import Thread

    id_a = kc.complete("a")
    id_b = kc.complete("b")

    def wait_for_b():
        wait_for_b.reply = kc._recv_reply(id_b, timeout=30)

    t = Thread(target=wait_for_b)
    t.start()
    # meanwhile, a's reply remains available for direct reading
    msg_a = kc.get_shell_msg(timeout=30)
    t.join()
    assert msg_a["parent_header"]["msg_id"] == id_a
    assert wait_for_b.reply["parent_header"]["msg_id"] == id_b

The asynchronous equivalent::

    kc: AsyncKernelClient

    id_a = kc.complete("a")
    id_b = kc.complete("b")

    reply_b, msg_a = await asyncio.gather(
        kc._async_recv_reply(id_b, timeout=30),
        kc.get_shell_msg(timeout=30),
    )

A timed-out wait leaves the late reply directly readable::

    msg_id = kc.complete("x")
    try:
        kc._recv_reply(msg_id, timeout=0.1)
    except TimeoutError:
        pass
    # when the kernel eventually answers, the reply is still collectable
    late_reply = kc.get_shell_msg(timeout=30)
    assert late_reply["parent_header"]["msg_id"] == msg_id
