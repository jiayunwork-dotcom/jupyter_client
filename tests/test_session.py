"""test building messages with Session"""

# Copyright (c) Jupyter Development Team.
# Distributed under the terms of the Modified BSD License.
import hmac
import math
import os
import platform
import uuid
import warnings
from datetime import datetime
from pickle import PicklingError
from unittest import mock

import pytest
import zmq
from dateutil.tz import tzlocal
from tornado import ioloop
from traitlets import TraitError
from zmq.eventloop.zmqstream import ZMQStream

from jupyter_client import jsonutil
from jupyter_client import session as ss


def _bad_packer(obj):
    raise TypeError("I don't work")


def _bad_unpacker(bytes):
    raise TypeError("I don't work either")


@pytest.fixture
def no_copy_threshold():
    """Disable zero-copy optimizations in pyzmq >= 17"""
    with mock.patch.object(zmq, "COPY_THRESHOLD", 1, create=True):
        yield


@pytest.fixture()
def session():
    return ss.Session()


serializers = [
    ("json", ss.json_packer, ss.json_unpacker),
    ("pickle", ss.pickle_packer, ss.pickle_unpacker),
]
if ss.has_orjson:
    serializers.append(("orjson", ss.orjson_packer, ss.orjson_unpacker))
if ss.has_msgpack:
    serializers.append(("msgpack", ss.msgpack_packer, ss.msgpack_unpacker))


@pytest.mark.usefixtures("no_copy_threshold")
class TestSession:
    def assertEqual(self, a, b):
        assert a == b, (a, b)

    def assertTrue(self, a):
        assert a, a

    def test_msg(self, session):
        """message format"""
        msg = session.msg("execute")
        thekeys = {"header", "parent_header", "metadata", "content", "msg_type", "msg_id"}
        s = set(msg.keys())
        self.assertEqual(s, thekeys)
        self.assertTrue(isinstance(msg["content"], dict))
        self.assertTrue(isinstance(msg["metadata"], dict))
        self.assertTrue(isinstance(msg["header"], dict))
        self.assertTrue(isinstance(msg["parent_header"], dict))
        self.assertTrue(isinstance(msg["msg_id"], str))
        self.assertTrue(isinstance(msg["msg_type"], str))
        self.assertEqual(msg["header"]["msg_type"], "execute")
        self.assertEqual(msg["msg_type"], "execute")

    @pytest.mark.parametrize(["packer", "pack", "unpack"], serializers)
    def test_serialize(self, session, packer, pack, unpack):
        session.packer = packer
        assert session.pack is pack
        assert session.unpack is unpack
        msg = session.msg("execute", content=dict(a=10, b=1.1))
        msg_list = session.serialize(msg, ident=b"foo")
        ident, msg_list = session.feed_identities(msg_list)
        new_msg = session.deserialize(msg_list)
        self.assertEqual(ident[0], b"foo")
        self.assertEqual(new_msg["msg_id"], msg["msg_id"])
        self.assertEqual(new_msg["msg_type"], msg["msg_type"])
        self.assertEqual(new_msg["header"], msg["header"])
        self.assertEqual(new_msg["content"], msg["content"])
        self.assertEqual(new_msg["parent_header"], msg["parent_header"])
        self.assertEqual(new_msg["metadata"], msg["metadata"])
        # ensure floats don't come out as Decimal:
        self.assertEqual(type(new_msg["content"]["b"]), type(msg["content"]["b"]))

    def test_default_secure(self, session):
        assert isinstance(session.key, bytes)
        assert isinstance(session.auth, hmac.HMAC)

    def test_send_sync(self, session):
        ctx = zmq.Context()
        A = ctx.socket(zmq.PAIR)
        B = ctx.socket(zmq.PAIR)
        A.bind("inproc://test")
        B.connect("inproc://test")

        msg = session.msg("execute", content=dict(a=10))
        session.send(A, msg, ident=b"foo", buffers=[b"bar"])

        ident, msg_list = session.feed_identities(B.recv_multipart())
        new_msg = session.deserialize(msg_list)
        self.assertEqual(ident[0], b"foo")
        self.assertEqual(new_msg["msg_id"], msg["msg_id"])
        self.assertEqual(new_msg["msg_type"], msg["msg_type"])
        self.assertEqual(new_msg["header"], msg["header"])
        self.assertEqual(new_msg["content"], msg["content"])
        self.assertEqual(new_msg["parent_header"], msg["parent_header"])
        self.assertEqual(new_msg["metadata"], msg["metadata"])
        self.assertEqual(new_msg["buffers"], [b"bar"])

        content = msg["content"]
        header = msg["header"]
        header["msg_id"] = session.msg_id
        parent = msg["parent_header"]
        metadata = msg["metadata"]
        header["msg_type"]
        session.send(
            A,
            None,
            content=content,
            parent=parent,
            header=header,
            metadata=metadata,
            ident=b"foo",
            buffers=[b"bar"],
        )
        ident, msg_list = session.feed_identities(B.recv_multipart())
        new_msg = session.deserialize(msg_list)
        self.assertEqual(ident[0], b"foo")
        self.assertEqual(new_msg["msg_id"], header["msg_id"])
        self.assertEqual(new_msg["msg_type"], msg["msg_type"])
        self.assertEqual(new_msg["header"], msg["header"])
        self.assertEqual(new_msg["content"], msg["content"])
        self.assertEqual(new_msg["metadata"], msg["metadata"])
        self.assertEqual(new_msg["parent_header"], msg["parent_header"])
        self.assertEqual(new_msg["buffers"], [b"bar"])

        header["msg_id"] = session.msg_id

        session.send(A, msg, ident=b"foo", buffers=[b"bar"])
        ident, new_msg = session.recv(B)
        self.assertEqual(ident[0], b"foo")
        self.assertEqual(new_msg["msg_id"], header["msg_id"])
        self.assertEqual(new_msg["msg_type"], msg["msg_type"])
        self.assertEqual(new_msg["header"], msg["header"])
        self.assertEqual(new_msg["content"], msg["content"])
        self.assertEqual(new_msg["metadata"], msg["metadata"])
        self.assertEqual(new_msg["parent_header"], msg["parent_header"])
        self.assertEqual(new_msg["buffers"], [b"bar"])

        # buffers must support the buffer protocol
        with pytest.raises(TypeError):
            session.send(A, msg, ident=b"foo", buffers=[1])

        # buffers must be contiguous
        buf = memoryview(os.urandom(16))
        with pytest.raises(ValueError):
            session.send(A, msg, ident=b"foo", buffers=[buf[::2]])

        A.close()
        B.close()
        ctx.term()

    async def test_send(self, session):
        ctx = zmq.asyncio.Context()
        A = ctx.socket(zmq.PAIR)
        B = ctx.socket(zmq.PAIR)
        A.bind("inproc://test")
        B.connect("inproc://test")

        msg = session.msg("execute", content=dict(a=10))
        session.send(A, msg, ident=b"foo", buffers=[b"bar"])

        ident, msg_list = session.feed_identities(await B.recv_multipart())
        new_msg = session.deserialize(msg_list)
        self.assertEqual(ident[0], b"foo")
        self.assertEqual(new_msg["msg_id"], msg["msg_id"])
        self.assertEqual(new_msg["msg_type"], msg["msg_type"])
        self.assertEqual(new_msg["header"], msg["header"])
        self.assertEqual(new_msg["content"], msg["content"])
        self.assertEqual(new_msg["parent_header"], msg["parent_header"])
        self.assertEqual(new_msg["metadata"], msg["metadata"])
        self.assertEqual(new_msg["buffers"], [b"bar"])

        content = msg["content"]
        header = msg["header"]
        header["msg_id"] = session.msg_id
        parent = msg["parent_header"]
        metadata = msg["metadata"]
        header["msg_type"]
        session.send(
            A,
            None,
            content=content,
            parent=parent,
            header=header,
            metadata=metadata,
            ident=b"foo",
            buffers=[b"bar"],
        )
        ident, msg_list = session.feed_identities(await B.recv_multipart())
        new_msg = session.deserialize(msg_list)
        self.assertEqual(ident[0], b"foo")
        self.assertEqual(new_msg["msg_id"], header["msg_id"])
        self.assertEqual(new_msg["msg_type"], msg["msg_type"])
        self.assertEqual(new_msg["header"], msg["header"])
        self.assertEqual(new_msg["content"], msg["content"])
        self.assertEqual(new_msg["metadata"], msg["metadata"])
        self.assertEqual(new_msg["parent_header"], msg["parent_header"])
        self.assertEqual(new_msg["buffers"], [b"bar"])

        header["msg_id"] = session.msg_id

        session.send(A, msg, ident=b"foo", buffers=[b"bar"])
        ident, new_msg = session.recv(B)
        self.assertEqual(ident[0], b"foo")
        self.assertEqual(new_msg["msg_id"], header["msg_id"])
        self.assertEqual(new_msg["msg_type"], msg["msg_type"])
        self.assertEqual(new_msg["header"], msg["header"])
        self.assertEqual(new_msg["content"], msg["content"])
        self.assertEqual(new_msg["metadata"], msg["metadata"])
        self.assertEqual(new_msg["parent_header"], msg["parent_header"])
        self.assertEqual(new_msg["buffers"], [b"bar"])

        # buffers must support the buffer protocol
        with pytest.raises(TypeError):
            session.send(A, msg, ident=b"foo", buffers=[1])

        # buffers must be contiguous
        buf = memoryview(os.urandom(16))
        with pytest.raises(ValueError):
            session.send(A, msg, ident=b"foo", buffers=[buf[::2]])

        A.close()
        B.close()
        ctx.term()

    def test_args(self, session):
        """initialization arguments for Session"""
        s = session
        self.assertEqual(s.username, os.environ.get("USER", "username"))

        s = ss.Session()
        self.assertEqual(s.username, os.environ.get("USER", "username"))

        with pytest.raises(TraitError):
            ss.Session(pack="hi")
        with pytest.raises(TraitError):
            ss.Session(unpack="hi")
        u = str(uuid.uuid4())
        s = ss.Session(username="carrot", session=u)
        self.assertEqual(s.session, u)
        self.assertEqual(s.username, "carrot")

    @pytest.mark.skipif(platform.python_implementation() == "PyPy", reason="Test fails on PyPy")
    def test_tracking_sync(self, session):
        """test tracking messages"""
        ctx = zmq.Context()
        a = ctx.socket(zmq.PAIR)
        b = ctx.socket(zmq.PAIR)
        a.bind("inproc://test")
        b.connect("inproc://test")
        s = session
        s.copy_threshold = 1
        loop = ioloop.IOLoop(make_current=False)
        ZMQStream(a, io_loop=loop)
        msg = s.send(a, "hello", track=False)
        self.assertTrue(msg["tracker"] is ss.DONE)
        msg = s.send(a, "hello", track=True)
        self.assertTrue(isinstance(msg["tracker"], zmq.MessageTracker))
        M = zmq.Message(b"hi there", track=True)
        msg = s.send(a, "hello", buffers=[M], track=True)
        t = msg["tracker"]
        self.assertTrue(isinstance(t, zmq.MessageTracker))
        with pytest.raises(zmq.NotDone):
            t.wait(0.1)
        del M
        with pytest.raises(zmq.NotDone):
            t.wait(1)  # this will raise
        a.close()
        b.close()
        ctx.term()

    @pytest.mark.skipif(platform.python_implementation() == "PyPy", reason="Test fails on PyPy")
    async def test_tracking(self, session):
        """test tracking messages"""
        ctx = zmq.asyncio.Context()
        a = ctx.socket(zmq.PAIR)
        b = ctx.socket(zmq.PAIR)
        a.bind("inproc://test")
        b.connect("inproc://test")
        s = session
        s.copy_threshold = 1
        loop = ioloop.IOLoop(make_current=False)

        msg = s.send(a, "hello", track=False)
        self.assertTrue(msg["tracker"] is ss.DONE)
        msg = s.send(a, "hello", track=True)
        self.assertTrue(isinstance(msg["tracker"], zmq.MessageTracker))
        M = zmq.Message(b"hi there", track=True)
        msg = s.send(a, "hello", buffers=[M], track=True)
        t = msg["tracker"]
        self.assertTrue(isinstance(t, zmq.MessageTracker))
        with pytest.raises(zmq.NotDone):
            t.wait(0.1)
        del M
        with pytest.raises(zmq.NotDone):
            t.wait(1)  # this will raise
        a.close()
        b.close()
        ctx.term()

    def test_unique_msg_ids(self, session):
        """test that messages receive unique ids"""
        ids = set()
        for i in range(2**12):
            h = session.msg_header("test")
            msg_id = h["msg_id"]
            self.assertTrue(msg_id not in ids)
            ids.add(msg_id)

    def test_feed_identities(self, session):
        """scrub the front for zmq IDENTITIES"""
        content = dict(code="whoda", stuff=object())
        session.msg("execute", content=content)

    def test_session_id(self):
        session = ss.Session()
        # get bs before us
        bs = session.bsession
        us = session.session
        self.assertEqual(us.encode("ascii"), bs)
        session = ss.Session()
        # get us before bs
        us = session.session
        bs = session.bsession
        self.assertEqual(us.encode("ascii"), bs)
        # change propagates:
        session.session = "something else"
        bs = session.bsession
        us = session.session
        self.assertEqual(us.encode("ascii"), bs)
        session = ss.Session(session="stuff")
        # get us before bs
        self.assertEqual(session.bsession, session.session.encode("ascii"))
        self.assertEqual(b"stuff", session.bsession)

    def test_zero_digest_history(self):
        session = ss.Session(digest_history_size=0)
        for i in range(11):
            session._add_digest(uuid.uuid4().bytes)
        self.assertEqual(len(session.digest_history), 0)

    def test_cull_digest_history(self):
        session = ss.Session(digest_history_size=100)
        for i in range(100):
            session._add_digest(uuid.uuid4().bytes)
        self.assertTrue(len(session.digest_history) == 100)
        session._add_digest(uuid.uuid4().bytes)
        self.assertTrue(len(session.digest_history) == 91)
        for i in range(9):
            session._add_digest(uuid.uuid4().bytes)
        self.assertTrue(len(session.digest_history) == 100)
        session._add_digest(uuid.uuid4().bytes)
        self.assertTrue(len(session.digest_history) == 91)

    def assertIn(self, a, b):
        assert a in b

    def test_bad_pack(self):
        try:
            ss.Session(pack=_bad_packer)
        except ValueError as e:
            self.assertIn("could not serialize", str(e))
            self.assertIn("don't work", str(e))
        else:
            raise ValueError("Should have raised ValueError")

    def test_bad_unpack(self):
        try:
            ss.Session(unpack=_bad_unpacker)
        except ValueError as e:
            self.assertIn("could not handle output", str(e))
            self.assertIn("don't work either", str(e))
        else:
            raise ValueError("Should have raised ValueError")

    def test_bad_packer(self):
        try:
            ss.Session(packer=__name__ + "._bad_packer")
        except ValueError as e:
            self.assertIn("could not serialize", str(e))
            self.assertIn("don't work", str(e))
        else:
            raise ValueError("Should have raised ValueError")

    def test_bad_unpacker(self):
        try:
            ss.Session(unpacker=__name__ + "._bad_unpacker")
        except ValueError as e:
            self.assertIn("could not handle output", str(e))
            self.assertIn("don't work either", str(e))
        else:
            raise ValueError("Should have raised ValueError")

    def test_bad_roundtrip(self):
        with pytest.raises(ValueError):
            ss.Session(unpack=lambda b: 5)

    def _datetime_test(self, session):
        content = dict(t=ss.utcnow())
        metadata = dict(t=ss.utcnow())
        p = session.msg("msg")
        msg = session.msg("msg", content=content, metadata=metadata, parent=p["header"])
        smsg = session.serialize(msg)
        msg2 = session.deserialize(session.feed_identities(smsg)[1])
        assert isinstance(msg2["header"]["date"], datetime)
        self.assertEqual(msg["header"], msg2["header"])
        self.assertEqual(msg["parent_header"], msg2["parent_header"])
        self.assertEqual(msg["parent_header"], msg2["parent_header"])
        assert isinstance(msg["content"]["t"], datetime)
        assert isinstance(msg["metadata"]["t"], datetime)
        assert isinstance(msg2["content"]["t"], str)
        assert isinstance(msg2["metadata"]["t"], str)
        self.assertEqual(msg["content"], jsonutil.extract_dates(msg2["content"]))
        self.assertEqual(msg["content"], jsonutil.extract_dates(msg2["content"]))

    def test_datetimes(self, session):
        self._datetime_test(session)

    def test_datetimes_pickle(self):
        session = ss.Session(packer="pickle")
        self._datetime_test(session)

    def test_datetimes_msgpack(self):
        msgpack = pytest.importorskip("msgpack")

        session = ss.Session(
            pack=msgpack.packb,
            unpack=lambda buf: msgpack.unpackb(buf, raw=False),
        )
        self._datetime_test(session)

    def test_send_raw_sync(self, session):
        ctx = zmq.Context()
        A = ctx.socket(zmq.PAIR)
        B = ctx.socket(zmq.PAIR)
        A.bind("inproc://test")
        B.connect("inproc://test")

        msg = session.msg("execute", content=dict(a=10))
        msg_list = [
            session.pack(msg[part]) for part in ["header", "parent_header", "metadata", "content"]
        ]
        session.send_raw(A, msg_list, ident=b"foo")

        ident, new_msg_list = session.feed_identities(B.recv_multipart())
        new_msg = session.deserialize(new_msg_list)
        self.assertEqual(ident[0], b"foo")
        self.assertEqual(new_msg["msg_type"], msg["msg_type"])
        self.assertEqual(new_msg["header"], msg["header"])
        self.assertEqual(new_msg["parent_header"], msg["parent_header"])
        self.assertEqual(new_msg["content"], msg["content"])
        self.assertEqual(new_msg["metadata"], msg["metadata"])

        A.close()
        B.close()
        ctx.term()

    async def test_send_raw(self, session):
        ctx = zmq.asyncio.Context()
        A = ctx.socket(zmq.PAIR)
        B = ctx.socket(zmq.PAIR)
        A.bind("inproc://test")
        B.connect("inproc://test")

        msg = session.msg("execute", content=dict(a=10))
        msg_list = [
            session.pack(msg[part]) for part in ["header", "parent_header", "metadata", "content"]
        ]
        session.send_raw(A, msg_list, ident=b"foo")

        ident, new_msg_list = session.feed_identities(B.recv_multipart().result())  # type:ignore
        new_msg = session.deserialize(new_msg_list)
        self.assertEqual(ident[0], b"foo")
        self.assertEqual(new_msg["msg_type"], msg["msg_type"])
        self.assertEqual(new_msg["header"], msg["header"])
        self.assertEqual(new_msg["parent_header"], msg["parent_header"])
        self.assertEqual(new_msg["content"], msg["content"])
        self.assertEqual(new_msg["metadata"], msg["metadata"])

        A.close()
        B.close()
        ctx.term()

    def test_clone(self, session):
        s = session
        s._add_digest("initial")
        s2 = s.clone()
        assert s2.session == s.session
        assert s2.digest_history == s.digest_history
        assert s2.digest_history is not s.digest_history
        digest = "abcdef"
        s._add_digest(digest)
        assert digest in s.digest_history
        assert digest not in s2.digest_history


@pytest.fixture()
def buffer_session():
    return ss.Session(buffer_auth=True, key=b"secret-key")


class TestBufferAuth:
    """Tests for Session buffer authentication (buffer_auth=True)."""

    def test_requires_key(self):
        with pytest.raises(ValueError):
            ss.Session(buffer_auth=True, key=b"")

    def test_requires_key_when_enabled_after_construction(self):
        session = ss.Session(key=b"secret-key")
        session.buffer_auth = True
        with pytest.raises(ValueError):
            session.key = b""
        # still enabled and usable with a key again
        session.key = b"another-key"
        assert session.buffer_auth is True

    def test_trait_default(self):
        session = ss.Session()
        assert session.buffer_auth is False

    def test_serialize_includes_buffers(self, buffer_session):
        msg = buffer_session.msg("execute", content=dict(a=10))
        frames = buffer_session.serialize(msg, ident=b"foo", buffers=[b"bar", b""])
        idents, rest = buffer_session.feed_identities(frames)
        assert idents == [b"foo"]
        # HMAC + 4 fields + 2 buffers (empty buffer counts as a frame)
        assert len(rest) == 7
        new_msg = buffer_session.deserialize(rest)
        assert new_msg["buffers"] == [b"bar", b""]

    def test_buffers_default_to_msg_buffers(self, buffer_session):
        msg = buffer_session.msg("execute", content=dict(a=10))
        msg["buffers"] = [b"from-msg"]
        frames = buffer_session.serialize(msg)
        _, rest = buffer_session.feed_identities(frames)
        new_msg = buffer_session.deserialize(rest)
        assert new_msg["buffers"] == [b"from-msg"]

    def test_missing_buffers_means_empty(self, buffer_session):
        msg = buffer_session.msg("execute")
        frames = buffer_session.serialize(msg)
        _, rest = buffer_session.feed_identities(frames)
        assert len(rest) == 5
        new_msg = buffer_session.deserialize(rest)
        assert new_msg["buffers"] == []

    def test_signature_covers_buffer_bytes(self, buffer_session):
        msg = buffer_session.msg("execute")
        frames = buffer_session.serialize(msg, buffers=[b"abc"])
        _, rest = buffer_session.feed_identities(frames)
        tampered = rest.copy()
        tampered[5] = b"abd"
        with pytest.raises(ValueError):
            buffer_session.deserialize(tampered)

    def test_signature_covers_buffer_order(self, buffer_session):
        msg = buffer_session.msg("execute")
        frames = buffer_session.serialize(msg, buffers=[b"aaa", b"bbb"])
        _, rest = buffer_session.feed_identities(frames)
        swapped = [*rest[:5], rest[6], rest[5]]
        with pytest.raises(ValueError):
            buffer_session.deserialize(swapped)

    def test_signature_covers_buffer_boundaries(self, buffer_session):
        # two buffers with the same concatenated bytes must not be equivalent
        msg = buffer_session.msg("execute")
        frames = buffer_session.serialize(msg, buffers=[b"ab", b"cd"])
        _, rest = buffer_session.feed_identities(frames)
        merged = [*rest[:5], b"abcd"]
        with pytest.raises(ValueError):
            buffer_session.deserialize(merged)

        split = [*rest[:5], b"a", b"b", b"cd"]
        with pytest.raises(ValueError):
            buffer_session.deserialize(split)

    def test_empty_buffer_is_signed(self, buffer_session):
        msg = buffer_session.msg("execute")
        with_empty = buffer_session.feed_identities(buffer_session.serialize(msg, buffers=[b""]))[1]
        without = buffer_session.feed_identities(buffer_session.serialize(msg, buffers=[]))[1]
        # distinct signatures, and neither frame list verifies as the other
        assert with_empty[0] != without[0]
        with pytest.raises(ValueError):
            buffer_session.deserialize(with_empty[:5])
        with pytest.raises(ValueError):
            buffer_session.deserialize([*without[:5], b""])

    def test_rejects_legacy_signature_even_without_buffers(self, buffer_session):
        legacy = ss.Session(key=b"secret-key")  # buffer_auth=False
        msg = legacy.msg("execute")
        frames = legacy.serialize(msg)
        _, rest = legacy.feed_identities(frames)
        with pytest.raises(ValueError):
            buffer_session.deserialize(rest)

    def test_legacy_session_rejects_buffer_auth_signature(self, buffer_session):
        legacy = ss.Session(key=b"secret-key")
        msg = buffer_session.msg("execute")
        frames = buffer_session.serialize(msg, buffers=[b"x"])
        _, rest = buffer_session.feed_identities(frames)
        with pytest.raises(ValueError):
            legacy.deserialize(rest)

    def test_rejects_unsigned_message(self, buffer_session):
        msg = buffer_session.msg("execute")
        frames = buffer_session.feed_identities(buffer_session.serialize(msg, buffers=[b"x"]))[1]
        frames[0] = b""
        with pytest.raises(ValueError):
            buffer_session.deserialize(frames)

    def test_replay_rejected(self, buffer_session):
        msg = buffer_session.msg("execute")
        frames = buffer_session.feed_identities(buffer_session.serialize(msg, buffers=[b"x"]))[1]
        received = buffer_session.deserialize(frames)
        assert received["buffers"] == [b"x"]
        with pytest.raises(ValueError):
            buffer_session.deserialize(frames)

    def test_peek_does_not_consume_message(self, buffer_session):
        msg = buffer_session.msg("execute")
        frames = buffer_session.feed_identities(buffer_session.serialize(msg, buffers=[b"x"]))[1]
        peeked = buffer_session.deserialize(frames, content=False)
        assert peeked["content"] == frames[4]
        # full reception still succeeds after the peek
        received = buffer_session.deserialize(frames)
        assert received["msg_id"] == msg["msg_id"]
        # and now a replay is rejected
        with pytest.raises(ValueError):
            buffer_session.deserialize(frames)

    def test_bad_signature_not_recorded(self, buffer_session):
        msg = buffer_session.msg("execute")
        frames = buffer_session.feed_identities(buffer_session.serialize(msg, buffers=[b"x"]))[1]
        bad = frames.copy()
        bad[0] = b"0" * len(frames[0])
        for _ in range(2):
            with pytest.raises(ValueError):
                buffer_session.deserialize(bad)
        # the genuine message is still accepted for the first time
        buffer_session.deserialize(frames)

    def test_unpack_failure_not_recorded(self, buffer_session):
        msg = buffer_session.msg("execute")
        frames = buffer_session.feed_identities(buffer_session.serialize(msg, buffers=[b"x"]))[1]
        broken = frames.copy()
        broken[1] = b"not-packed-data"
        # signature check fails first, so build a valid signature instead
        broken[0] = buffer_session.sign(broken[1:5], [b"x"])
        with pytest.raises(ValueError):
            buffer_session.deserialize(broken)
        # digest was not recorded, so replaying with a corrected field works
        fixed = frames.copy()
        buffer_session.deserialize(fixed)

    def test_concurrent_reception_single_success(self, buffer_session):
        import threading

        msg = buffer_session.msg("execute")
        frames = buffer_session.feed_identities(buffer_session.serialize(msg, buffers=[b"x"]))[1]
        results = []

        def receive():
            try:
                buffer_session.deserialize(frames)
            except ValueError:
                results.append("error")
            else:
                results.append("ok")

        threads = [threading.Thread(target=receive) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert results.count("ok") == 1
        assert results.count("error") == 7

    def test_clone_keeps_mode_and_forks_history(self, buffer_session):
        msg = buffer_session.msg("execute")
        frames = buffer_session.feed_identities(buffer_session.serialize(msg, buffers=[b"x"]))[1]
        buffer_session.deserialize(frames)

        clone = buffer_session.clone()
        assert clone.buffer_auth is True
        # clone inherited the history: replay rejected there too
        with pytest.raises(ValueError):
            clone.deserialize(frames)
        # but its history is independent afterwards
        other_msg = buffer_session.msg("execute")
        other_frames = buffer_session.feed_identities(
            buffer_session.serialize(other_msg, buffers=[b"y"])
        )[1]
        clone.deserialize(other_frames)
        with pytest.raises(ValueError):
            clone.deserialize(other_frames)
        # original session never saw the clone's digest
        buffer_session.deserialize(other_frames)

    def test_send_roundtrip_sync(self, buffer_session):
        ctx = zmq.Context()
        A = ctx.socket(zmq.PAIR)
        B = ctx.socket(zmq.PAIR)
        A.bind("inproc://test-buffer-auth")
        B.connect("inproc://test-buffer-auth")

        msg = buffer_session.msg("execute", content=dict(a=10))
        buffer_session.send(A, msg, ident=b"foo", buffers=[b"bar", b"baz"])
        ident, new_msg = buffer_session.recv(B)
        assert ident == [b"foo"]
        assert new_msg["msg_id"] == msg["msg_id"]
        assert new_msg["buffers"] == [b"bar", b"baz"]

        A.close()
        B.close()
        ctx.term()

    def test_send_raw_roundtrip_sync(self, buffer_session):
        ctx = zmq.Context()
        A = ctx.socket(zmq.PAIR)
        B = ctx.socket(zmq.PAIR)
        A.bind("inproc://test-buffer-auth-raw")
        B.connect("inproc://test-buffer-auth-raw")

        msg = buffer_session.msg("execute", content=dict(a=10))
        msg_list = [
            buffer_session.pack(msg[part])
            for part in ["header", "parent_header", "metadata", "content"]
        ]
        msg_list.extend([b"raw1", b"raw2"])
        buffer_session.send_raw(A, msg_list, ident=b"foo")

        ident, new_msg = buffer_session.recv(B)
        assert ident == [b"foo"]
        assert new_msg["header"] == msg["header"]
        assert new_msg["buffers"] == [b"raw1", b"raw2"]

        A.close()
        B.close()
        ctx.term()

    def test_send_raw_without_buffers(self, buffer_session):
        ctx = zmq.Context()
        A = ctx.socket(zmq.PAIR)
        B = ctx.socket(zmq.PAIR)
        A.bind("inproc://test-buffer-auth-raw-empty")
        B.connect("inproc://test-buffer-auth-raw-empty")

        msg = buffer_session.msg("execute", content=dict(a=10))
        msg_list = [
            buffer_session.pack(msg[part])
            for part in ["header", "parent_header", "metadata", "content"]
        ]
        buffer_session.send_raw(A, msg_list, ident=b"foo")
        ident, new_msg = buffer_session.recv(B)
        assert ident == [b"foo"]
        assert new_msg["buffers"] == []

        A.close()
        B.close()
        ctx.term()

    def test_mutable_buffer_signed_bytes_are_stable(self, buffer_session):
        ctx = zmq.Context()
        A = ctx.socket(zmq.PAIR)
        B = ctx.socket(zmq.PAIR)
        A.bind("inproc://test-buffer-auth-mut")
        B.connect("inproc://test-buffer-auth-mut")

        # force the zero-copy send path: largest frame exceeds the threshold
        buffer_session.copy_threshold = 1
        payload = bytearray(b"hello world")
        msg = buffer_session.msg("execute")
        buffer_session.send(A, msg, buffers=[payload])
        # mutate the original buffer after sending: the signed/wire bytes must
        # be unaffected and verification must succeed
        payload[:] = b"XXXXX XXXXX"
        _, new_msg = buffer_session.recv(B)
        assert new_msg["buffers"] == [b"hello world"]

        # same guarantee through send_raw, which accepts copy=False directly
        payload2 = bytearray(b"raw mutable bytes")
        raw = buffer_session.msg("execute", content=dict(a=10))
        msg_list = [
            buffer_session.pack(raw[part])
            for part in ["header", "parent_header", "metadata", "content"]
        ]
        msg_list.append(payload2)
        buffer_session.send_raw(A, msg_list, copy=False)
        payload2[:] = b"*" * len(payload2)
        _, raw_msg = buffer_session.recv(B)
        assert raw_msg["buffers"] == [b"raw mutable bytes"]

        A.close()
        B.close()
        ctx.term()

    def test_received_buffers_keep_verified_bytes(self, buffer_session):
        ctx = zmq.Context()
        A = ctx.socket(zmq.PAIR)
        B = ctx.socket(zmq.PAIR)
        A.bind("inproc://test-buffer-auth-recv")
        B.connect("inproc://test-buffer-auth-recv")

        msg = buffer_session.msg("execute")
        buffer_session.send(A, msg, buffers=[b"frozen bytes"])
        raw = B.recv_multipart(copy=False)
        _, msg_list = buffer_session.feed_identities(raw, copy=False)
        new_msg = buffer_session.deserialize(msg_list, copy=False)
        buf = new_msg["buffers"][0]
        assert bytes(buf) == b"frozen bytes"
        # delivered buffers are read-only snapshots of the verified bytes
        with pytest.raises(TypeError):
            buf[0] = ord("Q")

        A.close()
        B.close()
        ctx.term()

    def test_route_ident_may_be_replaced(self, buffer_session):
        ctx = zmq.Context()
        A = ctx.socket(zmq.PAIR)
        B = ctx.socket(zmq.PAIR)
        A.bind("inproc://test-buffer-auth-ident")
        B.connect("inproc://test-buffer-auth-ident")

        msg = buffer_session.msg("execute")
        frames = buffer_session.serialize(msg, ident=b"original-ident", buffers=[b"x"])
        # swap the routing identity before delivery
        frames[0] = b"different-ident"
        idents, rest = buffer_session.feed_identities(frames)
        assert idents == [b"different-ident"]
        new_msg = buffer_session.deserialize(rest)
        assert new_msg["msg_id"] == msg["msg_id"]

        A.close()
        B.close()
        ctx.term()


def test_squash_unicode():
    assert ss.squash_unicode(dict(a="1")) == {b"a": b"1"}
    assert ss.squash_unicode(["a", 1]) == [b"a", 1]
    assert ss.squash_unicode("hi") == b"hi"


@pytest.mark.parametrize(
    ["description", "data"],
    [
        ("dict", [{"a": 1}, [{"a": 1}]]),
        ("infinite", [math.inf, ["inf", None]]),
        ("datetime", [datetime(2021, 4, 1, 12, tzinfo=tzlocal()), []]),
    ],
)
@pytest.mark.parametrize(["packer", "pack", "unpack"], serializers)
def test_serialize_objects(packer, pack, unpack, description, data):
    data_in, data_out_options = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = pack(data_in)
    unpacked = unpack(value)
    if (description == "infinite") and (packer in ["pickle", "msgpack"]):
        assert math.isinf(unpacked)
    elif description == "datetime":
        assert data_in == jsonutil.parse_date(unpacked)
    else:
        assert unpacked in data_out_options


@pytest.mark.parametrize(["packer", "pack", "unpack"], serializers)
def test_cannot_serialize(session, packer, pack, unpack):
    data = {"a": session}
    with pytest.raises((TypeError, ValueError, PicklingError)):
        pack(data)


@pytest.mark.parametrize("mode", ["packer", "unpacker"])
@pytest.mark.parametrize(["packer", "pack", "unpack"], serializers)
def test_pack_unpack(session, packer, pack, unpack, mode):
    s: ss.Session = session
    s.set_trait(mode, packer)
    assert s.pack is pack
    assert s.unpack is unpack
    mode_reverse = "unpacker" if mode == "packer" else "packer"
    assert getattr(s, mode_reverse) == packer


def test_message_cls():
    m = ss.Message(dict(a=1))
    foo = dict(m)  # type:ignore
    assert foo["a"] == 1
    assert m["a"] == 1, m["a"]
    assert "a" in m
    assert str(m) == "{'a': 1}"


def test_session_factory():
    s = ss.SessionFactory()
    s.log.info(str(s.context))
    s.context.destroy()
