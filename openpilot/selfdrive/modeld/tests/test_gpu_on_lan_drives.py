"""Whole drives through GpuOnLan in no time: a fake clock, a fake socket with a server behind it, and a fake on-device model."""
import base64
import itertools
import json
import math
import pickle
import random
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld import gpu_on_lan

OWN_S = .03  # what the on-device model takes
EPS = 1e-6
BIG = {"frame": slice(0, 1), "action": slice(1, 3)}  # the two models lay out their outputs differently
OWN = {"action": slice(0, 2), "frame": slice(2, 3)}


def reply(request_id, outputs, status="200 OK", size=None, drop=(), history=None):
  outputs = np.asarray(outputs, np.float32)
  head = json.dumps({"id": request_id, "parameters": {} if history is None else {"history_frames": history}, "outputs": [
    {"name": "outputs", "parameters": {"binary_data_size": outputs.nbytes if size is None else size}}]}).encode()
  headers = {"Inference-Header-Content-Length": len(head), "Content-Length": len(head) + outputs.nbytes}
  lines = "".join(f"{k}: {v}\r\n" for k, v in headers.items() if k not in drop)
  return f"HTTP/1.1 {status}\r\n{lines}\r\n".encode() + head + outputs.tobytes()


# what a server can do wrong, and the client has to notice: the parts that arrive
BROKEN = {
  "not finite": lambda i, o: [reply(i, [o[0], o[1], np.nan])],
  "other frame": lambda i, o: [reply(str(int(i) - 1), o)],
  "other status": lambda i, o: [reply(i, o, status="503 Busy")],
  "no length": lambda i, o: [reply(i, o, drop=("Content-Length",))],
  "no header length": lambda i, o: [reply(i, o, drop=("Inference-Header-Content-Length",))],
  "truncated": lambda i, o: [reply(i, o[:1], size=12)],
  "no outputs": lambda i, o: [reply(i, [])],
  "too few outputs": lambda i, o: [reply(i, o[:1])],
  "too many outputs": lambda i, o: [reply(i, [*o, 0.])],
  "lost history": lambda i, o: [reply(i, o, history=1)],
  "not http": lambda i, o: [b"\r\n\r\n"],
  "closed": lambda i, o: [b""],
  "closed in the middle": lambda i, o: [reply(i, o)[:40], b""],
  "reset": lambda i, o: [ConnectionResetError("reset")],
  "two answers": lambda i, o: [reply(i, o) + reply(i, o)],
}


class Clock:
  def __init__(self):
    self.now = 1000.

  def monotonic(self):
    return self.now

  def sleep(self, seconds):
    self.now += seconds


class Link:
  """The socket, and the server at its other end."""
  def __init__(self, drive):
    self.drive, self.clock = drive, drive.clock
    self.timeout, self.arriving, self.got = 0., [], []

  def close(self):
    self.arriving.clear()

  def settimeout(self, timeout):
    self.timeout = timeout

  def send(self, data):
    data = bytes(data)
    end = data.index(b"\r\n\r\n")
    headers = dict(line.lower().split(": ", 1) for line in data[:end].decode().split("\r\n")[1:])
    body = data[end + 4:]
    assert len(body) == int(headers["content-length"])
    request_id = json.loads(body[:int(headers["inference-header-content-length"])])["id"]
    frame = float(np.frombuffer(body[-8:], np.float32)[0])  # action_t comes last, and carries the number of the camera frame
    self.got.append(int(frame))
    delay, what = self.drive.server(int(request_id))
    outputs = [frame, *self.drive.big_asks]
    if what == "byte by byte":
      parts = [(k * .001, bytes([b])) for k, b in enumerate(reply(request_id, outputs))]
    else:
      parts = [(0., part) for part in (BROKEN[what](request_id, outputs) if what else [reply(request_id, outputs, history=len(self.got))])]
    self.arriving += [(self.clock.now + delay + later, part) for later, part in parts]
    return len(data)

  def recv(self, _):
    until = self.clock.now + self.timeout
    if self.arriving and self.arriving[0][0] <= until:
      when, data = self.arriving.pop(0)
      self.clock.now = max(self.clock.now, when)
      if isinstance(data, Exception):
        raise data
      return data
    if self.timeout == 0:
      raise BlockingIOError
    self.clock.now = until
    raise TimeoutError("timed out")


class Own:
  """The on-device model: takes OWN_S, and one frame after the other."""
  def __init__(self, drive):
    self.output_slices, self.drive, self.clock = OWN, drive, drive.clock
    self.ready, self.frame, self.asks = 0., -1., (0., 0.)

  def start(self, new_img, desire, traffic_convention, action_t):
    self.clock.now = max(self.clock.now, self.ready)
    self.ready = self.clock.now + OWN_S
    self.frame, self.asks = float(action_t[0]), self.drive.own_asks

  def finish(self):
    self.clock.now = max(self.clock.now, self.ready)
    return np.array([*self.asks, self.frame], np.float32)


class Drive:
  """Steps through GpuOnLan like modeld: a camera frame every DT_MDL, and the ones that come while infer() runs are dropped but for the newest.
  `server` says for the number of a request how long the answer takes and what is wrong with it ("" for nothing)."""
  def __init__(self, test, server, **limits):
    self.clock, self.server = Clock(), server
    self.big_asks, self.own_asks = (0., 0.), (0., 0.)  # lateral and longitudinal acceleration
    self.image: np.ndarray = np.zeros((2, 2), np.uint8)
    self.camera = round(self.clock.now / DT_MDL)
    self.calls, self.dropped, self.took = [], 0, 0.
    self.active, self.made = [], 0
    for name, value in {"time": self.clock, "Params": self._params, "cloudlog": Mock(), **limits}.items():
      patcher = patch.object(gpu_on_lan, name, value)
      patcher.start()
      test.addCleanup(patcher.stop)
    self.lan = gpu_on_lan.GpuOnLan("1.2.3.4")
    self.link = Link(self)
    self.lan._sock = cast(Any, self.link)
    self.lan.server_slices, self.lan._output_size = BIG, 3
    self.lan.own = cast(Any, Own(self))

  def _params(self):
    self.made += 1
    return SimpleNamespace(put_bool=lambda key, value: self.active.append((key, value)))

  def infer(self, desire=0):
    newest = int(self.clock.now / DT_MDL + EPS)
    if newest <= self.camera:
      newest = self.camera + 1
      self.clock.now = newest * DT_MDL
    self.dropped += newest - self.camera - 1
    self.camera = newest
    self.calls.append(newest)
    pulse = np.zeros(8, np.float32)
    pulse[desire] = desire > 0
    begin = self.clock.now
    outputs = self.lan.infer(self.image, pulse, np.zeros(2), np.array([newest, 0.], np.float32))
    self.took = self.clock.now - begin
    return outputs, self.lan.output_slices

  def frame(self, desire=0):
    outputs, slices = self.infer(desire)
    lateral, longitudinal = (float(a) for a in outputs[slices["action"]])
    return SimpleNamespace(who="big" if slices is BIG else "own", frame=int(outputs[slices["frame"]][0]), lateral=lateral,
                           longitudinal=longitudinal, took=self.took, failed=self.lan.failed is not None)


def late_once(n):
  return (.15 if n == 5 else .02), ""


def changes(frames):
  return sum(a.who != b.who for a, b in itertools.pairwise(frames))


class TestDrives(OpenpilotTestCase):
  def test_server_that_cannot_keep_up_with_the_camera_does_not_drive(self):
    for answer in (.045, .06, .09):  # none of them is late
      with self.subTest(answer):
        drive = Drive(self, lambda n, answer=answer: (answer, ""))
        frames = [drive.frame() for _ in range(2000)]
        assert drive.dropped < 25 and all(f.who == "own" for f in frames[60:]) and changes(frames) == 1
        assert not frames[1100].failed and frames[-1].failed  # Big Model Failed after a minute

  def test_server_that_is_slow_now_and_then_drives(self):
    drive = Drive(self, lambda n: (.08 if n % 10 == 0 else .025, ""))
    assert all(drive.frame().who == "big" for _ in range(1000))

  def test_on_device_model_does_not_wait_for_a_server_it_disagrees_with(self):
    drive = Drive(self, lambda n: (.15 if n == 5 else .02 if n < 150 else .09, ""))
    drive.big_asks = (.9, 0.)
    frames = [drive.frame() for _ in range(400)][20:]
    assert all(f.who == "own" and f.took <= gpu_on_lan.KEEP_UP_S + EPS for f in frames)

  def test_frame_leaves_before_the_on_device_model_starts(self):
    """The kernel only begins to send it while modeld sleeps. Where nobody waits for the answer, a moment has to do."""
    drive = Drive(self, late_once)
    drive.image = np.zeros((2, 6, 128, 256), np.uint8)
    link, own, clock = drive.link, drive.lan.own, drive.clock
    did, left = [], itertools.count(300_000, -50_000)  # the rest of the frame has left already

    def note(thing, name):
      do = getattr(thing, name)
      setattr(thing, name, lambda *args, **given: (did.append(name), do(*args, **given))[1])
    for name, thing in (("send", link), ("start", own), ("sleep", clock)):
      note(thing, name)

    def steps(unconfirmed):
      drive.lan._unconfirmed = unconfirmed
      did.clear()
      return drive.frame().who, did.count("sleep"), [k for k, _ in itertools.groupby(did)] == ["send", "sleep", "start"]
    assert steps(lambda: next(left)) == ("big", 3, True)  # 300, then 250, 200 and 150 kB
    who, sleeps, in_order = steps(lambda: 1 << 20)  # a link that is stuck
    assert who == "big" and in_order and 49 <= sleeps <= 51  # SEND_S
    assert steps(lambda: 0) == ("big", 1, True)
    for _ in range(5):  # one of them is late, and the server doesn't get the next one
      drive.frame()
    assert steps(lambda: 1 << 20) == ("own", 1, True) and drive.lan.failed is None

  def test_big_model_drives_again_only_where_both_agree(self):
    drive = Drive(self, late_once)
    drive.big_asks = (.4, 0.)
    assert [drive.frame().who for _ in range(300)][5:] == 295 * ["own"]
    drive.big_asks = (0., .6)
    assert all(drive.frame().who == "own" for _ in range(300))
    drive.big_asks = (.2, .4)
    assert drive.frame().who == "big"

  def test_short_stretch_in_which_the_server_is_a_bit_too_slow_is_one_fill_in(self):
    for name, slow in (("steady", lambda n: .042), ("jitter", lambda n: .036 if n % 2 else .046)):
      with self.subTest(name):
        drive = Drive(self, lambda n, slow=slow: (slow(n) if 200 <= n < 1100 else .025, ""))
        frames = [drive.frame() for _ in range(1500)]  # 45 s of it
        assert changes(frames) == 2 and frames[-1].who == "big"

  def test_single_slow_answer_does_not_start_the_wait_over(self):
    """An answer that is too slow for the big model to drive but there before the next frame leaves no gap in the server's history."""
    drive = Drive(self, lambda n: (.15 if n == 5 else .045 if n == 150 else .02, ""))
    who = [drive.frame().who for _ in range(300)]
    waits = gpu_on_lan.HISTORY_FRAMES + gpu_on_lan.KEEP_UP_FRAMES
    assert who.index("big", 5) - who.index("own") in range(waits, waits + 3 * gpu_on_lan.KEEP_UP_FRAMES)

  def test_healthy_server_does_not_fail_because_the_models_disagree(self):
    for ordinary in (lambda n: .02, lambda n: .045 if n in (700, 1300) else .02, lambda n: .041 if n % 90 == 0 else .031,
                     lambda n: .15 if n % 1000 == 0 else .02):
      with self.subTest():
        drive = Drive(self, lambda n, ordinary=ordinary: (.15 if n == 5 else ordinary(n + 1), ""))
        drive.big_asks = (0., .6)  # a bit more than LONG_AGREE, e.g. at a red light
        frames = [drive.frame() for _ in range(4500)]
        assert all(f.who == "own" for f in frames[5:]) and not frames[-1].failed
        said = [call.args[0] for call in cast(Any, gpu_on_lan.cloudlog).info.call_args_list]  # once a minute, as nobody else is told
        assert len(said) == 3 and all("has filled in for" in line and "apart by [0.0, 0.6]" in line for line in said)
        drive.big_asks = (0., 0.)
        assert "big" in [drive.frame().who for _ in range(200)]

  def test_server_that_is_late_now_and_then_does_not_fail(self):
    """Twice soon after it took over, then once in a while, and otherwise like on a real drive."""
    drive = Drive(self, lambda n: (.15 if n in (5, 400, 3000, 5000) else .055 if n % 650 == 0 else .025, ""))
    frames = [drive.frame() for _ in range(8000)]
    assert frames[-1].who == "big" and changes(frames) == 8

  def test_models_do_not_change_all_the_time(self):
    def ten_minutes(answer):
      drive = Drive(self, lambda n: (answer(n, drive.lan.driving), ""))
      return [drive.frame() for _ in range(12000)]
    for answer in (lambda n, driving: .15 if n % 200 == 199 else .02, lambda n, driving: .15 if n % 500 == 499 else .02,
                   lambda n, driving: .15 if n % 900 == 899 else .02, lambda n, driving: .045 if driving else .03):
      with self.subTest():
        frames = ten_minutes(answer)
        assert changes(frames) == 5 and frames[-1].failed  # 3 fill-ins

  def test_models_that_cannot_be_compared_do_not_change_back(self):
    drive = Drive(self, late_once)
    drive.lan.server_slices = {"frame": BIG["frame"]}
    drive.infer()
    for _ in range(300):
      drive.infer()
    assert drive.lan.failed is not None and drive.active == [("GpuOnLanActive", False)]

  def test_fade_does_not_carry_a_wild_request_over(self):
    drive = Drive(self, lambda n: (.02, "not finite" if n == 11 else ""))
    frames = []
    for n in range(20):
      drive.big_asks = (50. if n == 10 else 0., 0.)
      frames.append(drive.frame())
    assert [f.who for f in frames] == 11 * ["big"] + 9 * ["own"]
    assert max(abs(f.lateral) for f in frames if f.who == "own") <= gpu_on_lan.FADE_MAX

  def test_fade_does_not_keep_a_nan(self):
    """The on-device model's outputs aren't checked, as in modeld. Only that frame may be affected."""
    drive = Drive(self, late_once)
    lateral = []
    for n in range(300):
      drive.own_asks = (math.nan if n == 5 else 0., 0.)
      lateral.append(drive.frame().lateral)
    assert all(math.isfinite(a) for a in lateral[6:])

  def test_broken_answers_are_failures(self):
    """Whatever arrives, the on-device model drives from that frame or the next one on, and for the rest of the drive."""
    for what in BROKEN:
      with self.subTest(what):
        drive = Drive(self, lambda n, what=what: (.02, what if n == 5 else ""))
        frames, cameras = [], []
        for _ in range(30):
          frames.append(drive.frame())
          cameras.append(drive.camera)
        assert all(f.who == "big" for f in frames[:5]) and all(f.who == "own" and f.failed for f in frames[6:])
        assert [f.frame for f in frames] == cameras
        assert drive.active == [("GpuOnLanActive", False)] and drive.made == 1  # with a Params that lasts: one that goes away waits for the disk

  def test_answer_byte_by_byte_does_not_block(self):
    drive = Drive(self, lambda n: (.02, "byte by byte" if n == 5 else ""))
    frames = [drive.frame() for _ in range(200)]
    assert frames[5].who == "own" and frames[-1].who == "big" and drive.lan.failed is None
    assert max(f.took for f in frames) <= gpu_on_lan.LATE_S + EPS

  def test_random_drives(self):
    """Random delays, errors, desires and differences between the models. For every frame:
    1. what infer() returns belongs to the current camera frame, with the slices of the model that it is from
    2. no call takes longer than LATE_S
    3. once failed it stays failed, the on-device model drives, and GpuOnLanActive was set to False exactly once; never without a failure
    4. where the models change, the lateral request stays what it was, up to FADE_MAX. Elsewhere it moves by no more than the driving model's
       own request does, plus the part of the remaining difference that fades out in a frame
    5. the big model takes over only if both ask for about the same, no desire began within SETTLED_FRAMES, and the server got the current
       frame and the HISTORY_FRAMES before it without a gap"""
    limits = {"TIMEOUT_S": .5, "SLOW_S": 3., "HISTORY_FRAMES": 12, "SETTLED_FRAMES": 20, "KEEP_UP_FRAMES": 4}
    history, settled = limits["HISTORY_FRAMES"], limits["SETTLED_FRAMES"]
    fades = 1 - math.exp(-DT_MDL / gpu_on_lan.FADE_S)
    rng = random.Random(1)
    kinds = tuple(BROKEN)
    takeovers = failures = 0

    for sequence in range(2000):
      p_late, p_error = rng.choice((0., .02, .1, .5)), rng.choice((0., 0., 0., .01))
      p_desire, apart = rng.choice((0., .02)), rng.choice((0., .2, 1.))

      def server(n, p_late=p_late, p_error=p_error):
        what = rng.choice(kinds) if n > 0 and rng.random() < p_error else ""
        if rng.random() >= p_late:
          return rng.uniform(.005, .045), what
        return rng.uniform(*rng.choice(((.05, .1), (.1, .3), (.3, 1.)))), what

      drive = Drive(self, server, **limits)
      last, last_raw, since_desire = None, 0., settled
      for n in range(80):
        where = f"sequence {sequence}, frame {n}"
        drive.own_asks = (2 * math.sin(n / 10) + rng.uniform(-.1, .1), rng.uniform(-.1, .1))
        lateral, longitudinal = drive.own_asks
        drive.big_asks = (lateral + apart * rng.uniform(-1, 1), longitudinal + apart * rng.uniform(-1, 1))
        desire = 3 if rng.random() < p_desire else 0
        since_desire = 0 if desire else since_desire + 1

        f = drive.frame(desire)
        raw = (drive.big_asks if f.who == "big" else drive.own_asks)[0]

        assert f.frame == drive.camera, where  # 1
        assert f.took <= gpu_on_lan.LATE_S + EPS, f"{where}: {f.took}"  # 2
        assert drive.active == ([("GpuOnLanActive", False)] if f.failed else []), where  # 3
        assert not (f.failed and f.who == "big"), where
        if last is not None:
          assert f.failed or not last.failed, where
          moved = abs(f.lateral - last.lateral)  # 4
          if f.who != last.who:
            allowed = max(0., abs(last.lateral - raw) - gpu_on_lan.FADE_MAX)
          else:
            allowed = abs(raw - last_raw) + fades * abs(last.lateral - last_raw)
          assert moved <= allowed + 1e-4, f"{where}: {moved} > {allowed}"
          if f.who == "big" and last.who == "own":  # 5
            takeovers += 1
            lateral, longitudinal = (abs(b - o) for b, o in zip(drive.big_asks, drive.own_asks, strict=True))
            assert lateral < gpu_on_lan.LAT_AGREE + 1e-4 and longitudinal < gpu_on_lan.LONG_AGREE + 1e-4, where
            assert since_desire >= settled, where
            assert drive.link.got[-history - 1:] == drive.calls[-history - 1:], where
        last, last_raw = f, raw
      failures += drive.lan.failed is not None

    assert takeovers > 50 and failures > 50, (takeovers, failures)  # the sequences got to what they are for


class TestOnDeviceModel(OpenpilotTestCase):
  def test_runs_what_modeld_loads(self):
    """With a small recurrent model, in the format of modeld's. It is made of modeld's and tinygrad's internals: this fails if a merge changes
    them, which would only show as a big model that never drives."""
    from tinygrad import Device, Tensor, TinyJit
    from openpilot.selfdrive.modeld import helpers

    device = Device.DEFAULT
    inputs = {"new_img": ((1, 4), "uint8", device), "desire": ((1, 2), "float32", device), "state_q": ((1, 4), "float32", device)}
    outputs = {"outputs": ((1, 5), "float32", device), "next_state_q": ((1, 4), "float32", device)}

    @TinyJit
    def run(output_buffers, new_img, desire, state_q):
      state = (state_q * .5 + new_img.float()).contiguous().realize()
      Tensor.realize(output_buffers["outputs"].assign(state.cat(desire.sum(axis=1, keepdim=True), dim=1)),
                     output_buffers["next_state_q"].assign(state))

    def zeros(specs):
      return {name: Tensor(np.zeros(shape, dtype), device=device).realize() for name, (shape, dtype, _) in specs.items()}
    for _ in range(3):
      run(output_buffers=zeros(outputs), **zeros(inputs))
    slices = base64.b64encode(pickle.dumps({"state": slice(0, 4), "desire": slice(4, 5)}))
    jits = {"run": run, "input_specs": inputs, "output_specs": outputs, "metadata": {"metadata": {"output_slices": slices}}}

    with patch.object(helpers, "modeld_pkl_path", lambda chestnut: "small" if not chestnut else "big"), \
         patch.object(helpers, "load_oob", lambda path: {"small": jits}[path]):
      model = gpu_on_lan.OnDeviceModel()
    assert model.output_slices == {"state": slice(0, 4), "desire": slice(4, 5)}
    state, rng = np.zeros(4), np.random.default_rng(0)
    for n in range(12):  # its history starts empty, and goes on if nobody asks for the outputs of a frame
      image, desire = rng.integers(0, 256, (1, 4), np.uint8), rng.random(2, np.float32)
      state = state * .5 + image[0]
      model.start(new_img=image, desire=desire)
      if n % 3 != 1:
        got = model.finish()
        np.testing.assert_allclose(got[model.output_slices["state"]], state, rtol=1e-5)
        np.testing.assert_allclose(got[model.output_slices["desire"]], desire.sum(), rtol=1e-5)
