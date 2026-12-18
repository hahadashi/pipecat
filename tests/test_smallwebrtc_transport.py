#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the SmallWebRTC transport client.

Covers app-message delivery in `SmallWebRTCClient.send_message` /
`SmallWebRTCConnection.send_app_message`:

1. **Pre-open buffering** — messages sent before the data channel is open
   (including before the peer connection is established) are queued and
   flushed, in order, once the channel opens. A channel created by the
   remote peer arrives from aiortc already open, so the flush must fire on
   channel arrival, not only on the "open" event.

2. **Closing discard** — messages sent while the connection is closing are
   discarded.

And the `MediaStreamError` handling in
`SmallWebRTCClient.read_audio_frame` and `read_video_frame`:

1. **Park on dead track** — when the underlying aiortc track is permanently
   raising `MediaStreamError`, the iterator must stop calling `recv()` on it
   (clear the track reference) so we don't busy-loop a CPU core. Without the
   fix, the loop hits `recv()` ~100 times per second indefinitely.

2. **Renegotiation resumes** — after the dead track is replaced by a fresh
   one (the same mechanism `_handle_client_connected` uses), the iterator
   must pick up frames from the new track. A plain `break` on
   `MediaStreamError` would terminate the iterator and regress this path.
"""

import asyncio
import fractions
import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

# The `webrtc` extra is optional; skip the whole module when it (and its
# transitive `av` dependency) is unavailable, matching the default CI unit
# test environment which does not install extras.
pytest.importorskip("aiortc")
pytest.importorskip("av")

from aiortc.mediastreams import MediaStreamError  # noqa: E402
from av import AudioFrame, VideoFrame  # noqa: E402

from pipecat.clocks.system_clock import SystemClock  # noqa: E402
from pipecat.frames.frames import (  # noqa: E402
    CancelFrame,
    InterruptionFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup  # noqa: E402
from pipecat.services.volcengine.tts import (  # noqa: E402
    LOCAL_PLAYOUT_INTERRUPTED,
    VolcengineTTSService,
)
from pipecat.transports.base_output import AudioPlayback, BaseOutputTransport  # noqa: E402
from pipecat.transports.base_transport import TransportParams  # noqa: E402
from pipecat.transports.smallwebrtc.connection import (  # noqa: E402
    SmallWebRTCConnection,
)
from pipecat.transports.smallwebrtc.transport import (  # noqa: E402
    CAM_VIDEO_SOURCE,
    SCREEN_VIDEO_SOURCE,
    RawAudioTrack,
    SmallWebRTCCallbacks,
    SmallWebRTCClient,
    SmallWebRTCOutputTransport,
    SmallWebRTCTransport,
)
from pipecat.utils.asyncio.task_manager import TaskManager  # noqa: E402


class FakeDataChannel:
    """Stands in for an aiortc `RTCDataChannel` received from the remote peer."""

    def __init__(self, ready_state="open"):
        self.readyState = ready_state
        self.sent = []
        self._handlers = {}

    def send(self, message):
        self.sent.append(message)

    def on(self, event):
        def register(handler):
            self._handlers[event] = handler
            return handler

        return register

    async def fire(self, event):
        await self._handlers[event]()

    @property
    def sent_types(self):
        return [json.loads(m)["type"] for m in self.sent]


async def _noop(*args):
    pass


def _make_client():
    connection = SmallWebRTCConnection()
    callbacks = SmallWebRTCCallbacks(
        on_app_message=_noop,
        on_client_connected=_noop,
        on_client_disconnected=_noop,
        on_track_status=_noop,
    )
    return SmallWebRTCClient(connection, callbacks), connection


def _message(message_type):
    return OutputTransportMessageUrgentFrame(message={"type": message_type})


class TestSendMessage(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client, self.connection = _make_client()

    async def asyncTearDown(self):
        await self.connection._pc.close()

    async def test_queues_before_connection_and_flushes_on_channel_arrival(self):
        """Messages sent pre-connect are buffered and flushed in order.

        The data channel is created by the remote peer, so aiortc emits
        "datachannel" with the channel already open and no "open" event
        follows — the flush must happen on arrival.
        """
        for message_type in ("user-mute-started", "metrics", "bot-ready"):
            await self.client.send_message(_message(message_type))
        self.assertEqual(len(self.connection._outgoing_messages_queue), 3)

        channel = FakeDataChannel()
        self.connection._pc.emit("datachannel", channel)

        self.assertEqual(channel.sent_types, ["user-mute-started", "metrics", "bot-ready"])
        self.assertEqual(self.connection._outgoing_messages_queue, [])

    async def test_flushes_on_open_event_when_channel_arrives_connecting(self):
        """A channel that arrives before opening flushes when "open" fires."""
        await self.client.send_message(_message("user-mute-started"))

        channel = FakeDataChannel(ready_state="connecting")
        self.connection._pc.emit("datachannel", channel)
        self.assertEqual(channel.sent, [])

        channel.readyState = "open"
        await channel.fire("open")
        self.assertEqual(channel.sent_types, ["user-mute-started"])

    async def test_sends_directly_when_channel_open(self):
        channel = FakeDataChannel()
        self.connection._pc.emit("datachannel", channel)

        await self.client.send_message(_message("server-message"))
        self.assertEqual(channel.sent_types, ["server-message"])
        self.assertEqual(self.connection._outgoing_messages_queue, [])

    async def test_discards_when_closing(self):
        channel = FakeDataChannel()
        self.connection._pc.emit("datachannel", channel)
        self.client._closing = True

        await self.client.send_message(_message("server-message"))
        self.assertEqual(channel.sent, [])
        self.assertEqual(self.connection._outgoing_messages_queue, [])


def _make_audio_self(track):
    fake = MagicMock()
    fake._audio_input_track = track
    fake._webrtc_connection = MagicMock()
    fake._webrtc_connection.is_connected.return_value = True
    fake._in_sample_rate = 16_000
    fake._audio_in_channels = 1
    # Passthrough resampler.
    fake._audio_in_resampler.resample.side_effect = lambda f: [f]
    return fake


def _make_video_self(video_track=None, screen_track=None):
    fake = MagicMock()
    fake._video_input_track = video_track
    fake._screen_video_track = screen_track
    fake._webrtc_connection = MagicMock()
    fake._webrtc_connection.is_connected.return_value = True
    fake._webrtc_connection.pc_id = "test-pc"
    fake._convert_frame.side_effect = lambda arr, fmt: arr
    return fake


def _good_audio_frame():
    samples = 320  # 20 ms @ 16 kHz
    arr = np.zeros((1, samples), dtype=np.int16)
    f = AudioFrame.from_ndarray(arr, format="s16", layout="mono")
    f.sample_rate = 16_000
    f.pts = 0
    f.time_base = fractions.Fraction(1, 16_000)
    return f


def _good_video_frame():
    arr = np.zeros((4, 4, 3), dtype=np.uint8)
    f = VideoFrame.from_ndarray(arr, format="rgb24")
    f.pts = 0
    return f


class TestReadAudioFrameMediaStreamError(unittest.IsolatedAsyncioTestCase):
    async def test_parks_on_dead_track(self):
        """Dead track: iterator must null the track ref and stop calling recv().

        Without the fix this loop calls `track.recv()` ~100Hz forever, pinning
        a CPU core. With the fix, `_audio_input_track` is set to None on the
        first `MediaStreamError` and the loop parks on the `is None` gate.
        """
        track = MagicMock()
        track.recv = AsyncMock(side_effect=MediaStreamError("track ended"))
        fake = _make_audio_self(track)

        async def consume():
            async for _ in SmallWebRTCClient.read_audio_frame(fake):
                pass

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.2)
        task.cancel()
        try:
            await task
        except BaseException:
            pass

        # Exactly one recv() call: after MediaStreamError, the track ref is
        # cleared and the loop sleeps on `is None` instead of re-calling recv.
        self.assertEqual(track.recv.await_count, 1)
        self.assertIsNone(fake._audio_input_track)

    async def test_renegotiation_resumes(self):
        """After the dead track is replaced, the iterator must yield frames.

        This is the renegotiation path: a plain `break` on `MediaStreamError`
        would terminate the generator. The track-nulling fix lets the
        existing `is None: sleep; continue` gate wait for a fresh track from
        `_handle_client_connected`.
        """
        dead = MagicMock()
        dead.recv = AsyncMock(side_effect=MediaStreamError("track ended"))
        fresh = MagicMock()
        fresh.recv = AsyncMock(return_value=_good_audio_frame())
        fake = _make_audio_self(dead)

        yielded = 0

        async def consume():
            nonlocal yielded
            async for _ in SmallWebRTCClient.read_audio_frame(fake):
                yielded += 1
                if yielded >= 3:
                    break

        task = asyncio.create_task(consume())
        # Let the dead track raise + the loop park on `is None`.
        await asyncio.sleep(0.05)
        # Simulate _handle_client_connected reassigning a fresh track.
        fake._audio_input_track = fresh
        await asyncio.wait_for(task, timeout=1.0)

        self.assertEqual(dead.recv.await_count, 1)
        self.assertGreaterEqual(yielded, 3)


class TestReadVideoFrameMediaStreamError(unittest.IsolatedAsyncioTestCase):
    async def test_camera_parks_on_dead_track(self):
        track = MagicMock()
        track.recv = AsyncMock(side_effect=MediaStreamError("track ended"))
        fake = _make_video_self(video_track=track)

        async def consume():
            async for _ in SmallWebRTCClient.read_video_frame(fake, CAM_VIDEO_SOURCE):
                pass

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.2)
        task.cancel()
        try:
            await task
        except BaseException:
            pass

        self.assertEqual(track.recv.await_count, 1)
        self.assertIsNone(fake._video_input_track)

    async def test_screen_parks_on_dead_track(self):
        """Screen-share uses a separate track reference."""
        track = MagicMock()
        track.recv = AsyncMock(side_effect=MediaStreamError("track ended"))
        fake = _make_video_self(screen_track=track)

        async def consume():
            async for _ in SmallWebRTCClient.read_video_frame(fake, SCREEN_VIDEO_SOURCE):
                pass

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.2)
        task.cancel()
        try:
            await task
        except BaseException:
            pass

        self.assertEqual(track.recv.await_count, 1)
        self.assertIsNone(fake._screen_video_track)

    async def test_camera_renegotiation_resumes(self):
        dead = MagicMock()
        dead.recv = AsyncMock(side_effect=MediaStreamError("track ended"))
        fresh = MagicMock()
        fresh.recv = AsyncMock(return_value=_good_video_frame())
        fake = _make_video_self(video_track=dead)

        yielded = 0

        async def consume():
            nonlocal yielded
            async for _ in SmallWebRTCClient.read_video_frame(fake, CAM_VIDEO_SOURCE):
                yielded += 1
                if yielded >= 2:
                    break

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.05)
        fake._video_input_track = fresh
        await asyncio.wait_for(task, timeout=1.0)

        self.assertEqual(dead.recv.await_count, 1)
        self.assertGreaterEqual(yielded, 2)


def _browser_like_client():
    """An aiortc peer whose offer is shaped like the browser client's.

    Audio, camera and screen share transceivers plus a data channel, all
    bundled onto one transport, as browsers do by default.
    """
    from aiortc import RTCBundlePolicy, RTCConfiguration, RTCPeerConnection

    client = RTCPeerConnection(RTCConfiguration(bundlePolicy=RTCBundlePolicy.MAX_BUNDLE))
    client.addTransceiver("audio", direction="sendrecv")
    client.addTransceiver("video", direction="sendrecv")
    screen = client.addTransceiver("video", direction="sendonly")
    client.createDataChannel("chat")
    return client, screen


class TestBundledTransceivers(unittest.IsolatedAsyncioTestCase):
    """Every media section of a bundled offer shares one transport."""

    async def test_screen_share_transceiver_shares_the_transport(self):
        client, _screen = _browser_like_client()
        await client.setLocalDescription(await client.createOffer())

        connection = SmallWebRTCConnection()
        await connection.initialize(
            sdp=client.localDescription.sdp, type=client.localDescription.type
        )

        transports = {t.receiver.transport for t in connection.pc.getTransceivers()}
        self.assertEqual(len(connection.pc.getTransceivers()), 3)
        self.assertEqual(len(transports), 1)

        await connection.disconnect()
        await client.close()


class TestScreenShareDelivery(unittest.IsolatedAsyncioTestCase):
    """A screen share started after connecting reaches the bot's screen track.

    Both peers run in this process and connect over localhost, so the frames
    go through real ICE, DTLS and RTP, and through aiortc's routing of packets
    to receivers.
    """

    async def test_screen_share_frames_reach_the_screen_track(self):
        from aiortc import RTCSessionDescription
        from aiortc.mediastreams import VideoStreamTrack

        client, screen = _browser_like_client()
        await client.setLocalDescription(await client.createOffer())

        connection = SmallWebRTCConnection()
        try:
            await connection.initialize(
                sdp=client.localDescription.sdp, type=client.localDescription.type
            )
            answer = connection.get_answer()
            await client.setRemoteDescription(
                RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
            )
            for _ in range(100):
                if connection.pc.connectionState == "connected":
                    break
                await asyncio.sleep(0.1)
            self.assertEqual(connection.pc.connectionState, "connected")

            # The user starts sharing their screen after the call connects.
            screen.sender.replaceTrack(VideoStreamTrack())

            frame = await asyncio.wait_for(connection.screen_video_input_track().recv(), 10)
            self.assertIsInstance(frame, VideoFrame)
        finally:
            await connection.disconnect()
            await client.close()


class TestVideoJitterBuffer(unittest.IsolatedAsyncioTestCase):
    """The screen share receiver assembles frames larger than aiortc's default buffer."""

    def _connection(self):
        receivers = []
        for kind in ("audio", "video", "video"):
            receiver = MagicMock()
            receiver.track.kind = kind
            receiver._RTCRtpReceiver__jitter_buffer = default_buffer = object()
            receivers.append((receiver, default_buffer))
        connection = SmallWebRTCConnection()
        connection._pc = MagicMock()
        connection._pc.getTransceivers.return_value = [
            MagicMock(receiver=receiver) for receiver, _ in receivers
        ]
        return connection, receivers

    async def test_screen_share_frame_of_many_packets_is_assembled(self):
        from aiortc.rtp import RtpPacket

        connection, receivers = self._connection()
        connection.screen_video_input_track()
        jitter_buffer = receivers[2][0]._RTCRtpReceiver__jitter_buffer

        # A keyframe of 300 packets, then the first packet of the next frame,
        # which completes it.
        frame = None
        for seq in range(301):
            packet = RtpPacket(
                payload_type=96, sequence_number=seq, timestamp=0 if seq < 300 else 3000
            )
            packet._data = b"x"
            pli, assembled = jitter_buffer.add(packet)
            self.assertFalse(pli)
            frame = assembled or frame

        self.assertIsNotNone(frame)
        self.assertEqual(len(frame.data), 300)

    async def test_camera_keeps_the_default_buffer(self):
        connection, receivers = self._connection()
        connection.video_input_track()

        receiver, default_buffer = receivers[1]
        self.assertIs(receiver._RTCRtpReceiver__jitter_buffer, default_buffer)


class TestTrackStatus(unittest.IsolatedAsyncioTestCase):
    """The peer turning a source on or off is reported with the source."""

    async def test_turning_sources_on_and_off_reports_them(self):
        track_status = AsyncMock()
        connection = SmallWebRTCConnection()
        callbacks = SmallWebRTCCallbacks(
            on_app_message=_noop,
            on_client_connected=_noop,
            on_client_disconnected=_noop,
            on_track_status=track_status,
        )
        SmallWebRTCClient(connection, callbacks)

        for receiver_index, enabled in ((2, True), (2, False), (1, False), (0, False)):
            await connection._handle_signalling_message(
                {"type": "trackStatus", "receiver_index": receiver_index, "enabled": enabled}
            )
        await asyncio.sleep(0.05)

        self.assertEqual(
            [c.args for c in track_status.await_args_list],
            [
                ("screenVideo", True),
                ("screenVideo", False),
                ("camera", False),
                ("microphone", False),
            ],
        )


class TestDroppedOutputTrack(unittest.IsolatedAsyncioTestCase):
    """A write waiting on an output track ends when the track is dropped, or it would time out."""

    async def asyncSetUp(self):
        self.client, self.connection = _make_client()
        self.track = RawAudioTrack(16_000)
        self.client._audio_output_track = self.track
        self.write = self.track.add_audio_bytes(bytes(640))

    async def asyncTearDown(self):
        await self.connection._pc.close()

    async def test_stopping_the_track_ends_the_write(self):
        self.track.stop()

        self.assertTrue(self.write.done())
        self.assertFalse(self.write.result())

    async def test_peer_disconnected_ends_the_write(self):
        await self.client._handle_peer_disconnected()

        self.assertTrue(self.write.done())

    async def test_client_closed_ends_the_write(self):
        await self.client._handle_client_closed()

        self.assertTrue(self.write.done())


class TestStartedTTSInterruption(unittest.IsolatedAsyncioTestCase):
    async def test_report_playout_underrun_when_speech_resumes(self):
        track = RawAudioTrack(16000)
        pcm = b"\x01\x00" * 160
        clock = SimpleNamespace(time=time.time, monotonic=MagicMock(side_effect=[10.0, 10.075]))
        try:
            with (
                patch("pipecat.transports.smallwebrtc.transport.time", clock),
                patch("pipecat.transports.smallwebrtc.transport.logger") as logger,
            ):
                track.add_audio_bytes(pcm, interruptible_tts=True)
                await track.recv()
                await track.recv()
                logger.info.assert_not_called()
                track.add_audio_bytes(pcm, interruptible_tts=True)
                await track.recv()
                assert logger.info.call_args.args[0].endswith(
                    "event=tts_playout_underrun gap_ms={}"
                )
                assert logger.info.call_args.args[-1] == 75
        finally:
            track.stop()

    async def test_audio_waiting_for_its_first_frame_is_left_to_normal_interruption(self):
        track = RawAudioTrack(16_000)
        audio = track.add_audio_bytes(b"\x01\x00" * 320, interruptible_tts=True)
        try:
            self.assertFalse(track.discard_started_tts())
            self.assertFalse(audio.done())
            self.assertEqual(int((await track.recv()).to_ndarray()[0, 0]), 1)
            self.assertTrue(track.discard_started_tts())
            self.assertFalse(await audio)
        finally:
            track.stop()

    async def test_first_frame_only_confirms_the_live_utterance(self):
        delivered = []
        track = RawAudioTrack(16_000)
        stale, live = AudioPlayback(delivered.append), AudioPlayback(delivered.append)
        try:
            # A greeting and idle silence do not belong to either report.
            track.add_audio_bytes(b"\x01\x00" * 160, interruptible_tts=True)
            old = track.add_audio_bytes(b"\x02\x00" * 320, interruptible_tts=True, playback=stale)
            self.assertEqual(int((await track.recv()).to_ndarray()[0, 0]), 1)
            stale.cancelled = True
            self.assertFalse((await track.recv()).to_ndarray().any())
            self.assertFalse(await old)
            self.assertEqual(delivered, [])
            write = track.add_audio_bytes(b"\x03\x00" * 480, interruptible_tts=True, playback=live)
            self.assertEqual(int((await track.recv()).to_ndarray()[0, 0]), 3)
            self.assertEqual(delivered, [live])
            self.assertFalse(write.done())
            await track.recv()
            live.cancelled = True
            self.assertFalse((await track.recv()).to_ndarray().any())
            self.assertFalse(await write)
            self.assertEqual(delivered, [live])
        finally:
            track.stop()

    async def test_cancelled_write_does_not_block_next_utterance_without_silence(self):
        track = RawAudioTrack(16_000, auto_silence=False)
        playback = AudioPlayback(lambda _: self.fail("Revoked utterance started"))
        try:
            old = track.add_audio_bytes(bytes(640), interruptible_tts=True, playback=playback)
            playback.cancelled = True
            track.add_audio_bytes(b"\x04\x00" * 160)
            frame = await asyncio.wait_for(track.recv(), timeout=1)
            self.assertFalse(await old)
            self.assertEqual(int(frame.to_ndarray()[0, 0]), 4)
        finally:
            track.stop()

    async def test_output_preserves_marker_across_resampling_and_partial_chunks(self):
        client, connection = _make_client()
        track = client._audio_output_track = RawAudioTrack(16_000)
        client._can_send = MagicMock(return_value=True)
        output = SmallWebRTCOutputTransport(client, TransportParams(audio_out_enabled=True))
        direction = FrameDirection.DOWNSTREAM
        setup = FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=TaskManager(),
            pipeline_worker=SimpleNamespace(app_resources=None),
        )
        delivered = []
        playback = AudioPlayback(delivered.append)
        await BaseOutputTransport.setup(output, setup)
        await output.process_frame(StartFrame(audio_out_sample_rate=16_000), direction)
        try:
            # Ordinary audio shorter than a chunk must not acknowledge the
            # following tagged audio when the two are resampled.
            await output.process_frame(TTSAudioRawFrame(b"\x10\x00" * 120, 24_000, 1), direction)
            for _ in range(3):
                frame = TTSAudioRawFrame(b"\x40\x00" * 400, 24_000, 1)
                frame.metadata["audio_playback"] = playback
                await output.process_frame(frame, direction)
            await output.process_frame(TTSStoppedFrame(), direction)
            self.assertFalse(delivered)
            async with asyncio.timeout(2):
                while not (await track.recv()).to_ndarray().any():
                    pass
                self.assertFalse(delivered)
                while not delivered:
                    await track.recv()
                self.assertEqual(delivered, [playback])
                for _ in range(8):
                    await track.recv()
                self.assertEqual(delivered, [playback])
        finally:
            track.stop()
            await BaseOutputTransport.cancel(output, CancelFrame())
            await connection._pc.close()

    async def test_buffers_stop_and_new_audio_plays_while_provider_cancels(self):
        client, connection = _make_client()
        track = client._audio_output_track = RawAudioTrack(16_000)
        client._can_send = MagicMock(return_value=True)
        output = SmallWebRTCOutputTransport(client, TransportParams(audio_out_enabled=True))
        tts = VolcengineTTSService(api_key="test", speaker="test")
        direction = FrameDirection.DOWNSTREAM
        setup = FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=TaskManager(),
            pipeline_worker=SimpleNamespace(app_resources=None),
        )
        closing = asyncio.Event()
        finish_close = asyncio.Event()

        async def close_synthesis(_session):
            closing.set()
            await finish_close.wait()

        async def forward_interruption(frame, direction):
            if isinstance(frame, InterruptionFrame):
                await output.process_frame(frame, direction)

        tts._close_synthesis = close_synthesis
        tts.push_frame = forward_interruption
        await BaseOutputTransport.setup(output, setup)
        await output.process_frame(StartFrame(audio_out_sample_rate=16_000), direction)
        await tts.setup(setup)
        await tts.process_frame(StartFrame(audio_out_sample_rate=16_000), direction)

        def audio(value, context_id="old"):
            return TTSAudioRawFrame(bytes([value, 0]) * 640, 16_000, 1, context_id=context_id)

        async def next_non_silent_sample():
            while True:
                sample = int((await track.recv()).to_ndarray()[0, 0])
                if sample:
                    return sample

        try:
            async with asyncio.timeout(3):
                await tts.create_audio_context("old")
                tts._sessions["old"] = object()
                await output.process_frame(audio(1), direction)
                self.assertEqual(await next_non_silent_sample(), 1)
                interruption = InterruptionFrame()
                self.assertTrue(output.interrupt_started_playback(interruption))
                interruption.metadata[LOCAL_PLAYOUT_INTERRUPTED] = True
                await output.process_frame(audio(2), direction)
                await tts.process_frame(interruption, direction)
                await closing.wait()
                self.assertNotIn("old", tts._sessions)
                await tts.append_to_audio_context("old", audio(2))
                await output.process_frame(audio(3, context_id="new"), direction)
                self.assertEqual(await next_non_silent_sample(), 3)
        finally:
            finish_close.set()
            track.stop()
            await tts.process_frame(CancelFrame(), direction)
            await tts.cleanup()
            await BaseOutputTransport.cancel(output, CancelFrame())
            await connection._pc.close()


class TestRestartPeerConnection(unittest.IsolatedAsyncioTestCase):
    """A `restart_pc` reconnect moves the media to a new peer connection for the same client."""

    async def test_restart_pc_keeps_the_client_connected(self):
        from aiortc import RTCSessionDescription
        from aiortc.mediastreams import AudioStreamTrack

        connected = AsyncMock()
        disconnected = AsyncMock()
        connection = SmallWebRTCConnection()
        client = SmallWebRTCClient(
            connection,
            SmallWebRTCCallbacks(
                on_app_message=_noop,
                on_client_connected=connected,
                on_client_disconnected=disconnected,
                on_track_status=_noop,
            ),
        )
        peers = []

        async def offer(restart_pc=False):
            peer, _screen = _browser_like_client()
            peer.getTransceivers()[0].sender.replaceTrack(AudioStreamTrack())
            peers.append(peer)
            await peer.setLocalDescription(await peer.createOffer())
            sdp, sdp_type = peer.localDescription.sdp, peer.localDescription.type
            if restart_pc:
                await connection.renegotiate(sdp=sdp, type=sdp_type, restart_pc=True)
            else:
                await connection.initialize(sdp=sdp, type=sdp_type)
            answer = connection.get_answer()
            await peer.setRemoteDescription(
                RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
            )

        async def read_audio_frame():
            async for frame in client.read_audio_frame():
                return frame

        try:
            await offer()
            params = TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_in_sample_rate=16000,
                audio_out_sample_rate=16000,
            )
            await client.setup(params, MagicMock())
            await client.connect()
            self.assertIsNotNone(await asyncio.wait_for(read_audio_frame(), 10))

            await offer(restart_pc=True)
            await peers[0].close()

            self.assertIsNotNone(await asyncio.wait_for(read_audio_frame(), 10))
            self.assertIsNotNone(client._audio_output_track)
            self.assertIs(
                connection.pc.getTransceivers()[0].sender.track, client._audio_output_track
            )
            self.assertEqual(connected.await_count, 1)
            disconnected.assert_not_awaited()
        finally:
            await connection.disconnect()
            for peer in peers:
                await peer.close()


class TestSmallWebRTCTransportNames(unittest.TestCase):
    def test_input_and_output_processors_take_their_own_names(self):
        transport = SmallWebRTCTransport(
            webrtc_connection=MagicMock(),
            params=TransportParams(),
            input_name="webrtc-in",
            output_name="webrtc-out",
        )

        self.assertEqual(transport.input().name, "webrtc-in")
        self.assertEqual(transport.output().name, "webrtc-out")


if __name__ == "__main__":
    unittest.main()
