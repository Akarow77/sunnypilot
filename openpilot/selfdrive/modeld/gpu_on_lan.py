"""
GPU on LAN: the chestnut's big driving model, on a computer on the local network.

Speaks the KServe v2 / Open Inference Protocol over HTTP with the binary tensor data
extension, and the Triton sequence extension (sequence_id / sequence_start) for the
model's temporal state. The inputs are the driving model's non-state inputs (new_img, desire,
traffic_convention, action_t); the server keeps the state_* tensors, like Triton's implicit
sequence state.

It works like the chestnut: it connects while modeld starts (Big Model Loading), then the big model
drives. After an error or 3 s without an answer the on-device model drives for the rest of the drive
(Big Model Failed). With modeld it runs alongside until then, and fills in while answers are late (GpuOnLan).
With modeld_v2 it doesn't.
"""
import base64
import contextlib
import fcntl
import http.client
import json
import math
import pickle
import random
import socket
import struct
import sys
import time
from collections.abc import Callable
from typing import TypeVar, cast

import numpy as np

from openpilot.cereal import custom
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.system.hardware import usb_network

T = TypeVar("T")

DEFAULT_PORT = 8000  # KServe / Triton HTTP default
USB_TARGET = "usb"  # server is whatever is on the other end of the USB Ethernet link (see usb_network)
MODEL_NAME = "driving_policy"
TIMEOUT_S = 3.0  # like the chestnut's HCQDEV_WAIT_TIMEOUT_MS
CONNECT_RETRY_S = 1.0
SEND_S = 0.01  # a frame is 393 kB: 3 ms on the cable
UNDER_WAY = 128 << 10  # bytes: when the server has confirmed as many, the rest of a frame leaves without modeld's core. It is twice what the
                       # USB Ethernet adapter's driver takes at once
LOG_FRAMES = 1200  # a minute

# the fail-safe
LATE_S = 0.1  # the on-device model drives a frame whose answer takes longer: two camera frames. On real drives 2 of 109,000 did, but for one
              # stretch of 41 s in which every 12th or so did
KEEP_UP_S = 0.04  # and it drives if they take longer than this on average: about where modeld doesn't get done within the camera's 50 ms
KEEP_UP_FRAMES = 20  # the time constant of that average. On three real drives it was 30, 32 and 38 ms at most, and 42 in that stretch
SLOW_S = 60.  # the big model has failed if the server doesn't get fit for it to drive for as long
FILL_INS = 3  # or if the on-device model has to fill in as many times, each but the first within SLOW_S after the big model had returned
HISTORY_FRAMES = 132  # what the big models look back on
SETTLED_FRAMES = 200  # after a lane change or turn began: they take 10 s at most
LAT_AGREE = 0.3  # m/s^2, what the two models may differ in when the big one drives again
LONG_AGREE = 0.5
FADE_S = 0.3
FADE_MAX = 1.  # m/s^2: a model that asks for something else altogether may have been failing already


def parse_host(target: str) -> tuple[str, int]:
  host, port = target.strip(), ''
  if host.startswith('['):  # [v6]:port
    host, _, port = host[1:].partition(']')
  elif host.count(':') == 1:
    host, _, port = host.partition(':')
  port = port.strip(': ')
  return host, int(port) if port.isdecimal() else DEFAULT_PORT  # the settings take any text


def server_model(target: str, timeout: float = 1.0) -> str | None:
  """The model the server runs now, by the name it reports ("" if it reports none), or None if no server answers.
  For the settings between drives: modeld asks for itself when a drive starts."""
  host, port = parse_host(target.strip() or USB_TARGET)
  if host.lower() == USB_TARGET:
    host = usb_network.peer_address()
  if host is None:
    return None
  try:
    with contextlib.closing(http.client.HTTPConnection(host, port, timeout=timeout)) as conn:
      conn.request("GET", f"/v2/models/{MODEL_NAME}")
      resp = conn.getresponse()
      meta = json.loads(resp.read())
      return (meta["parameters"].get("model_name") or "") if resp.status == 200 else None
  except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
    return None


def modeld_runs() -> bool:
  """And not modeld_v2, with a model from sunnypilot's list. As the manager decides it."""
  from openpilot.sunnypilot.models.helpers import get_active_model_runner
  return get_active_model_runner() == custom.ModelManagerSP.Runner.stock


def encode_infer_request(seq: int, sequence_id: int, start: bool, tensors: dict[str, np.ndarray]) -> tuple[bytes, int]:
  datatypes = {np.dtype(np.uint8): "UINT8", np.dtype(np.float32): "FP32"}
  header = {
    "id": str(seq),
    "parameters": {"sequence_id": sequence_id, "sequence_start": start, "sequence_end": False},
    "inputs": [{"name": k, "shape": list(v.shape), "datatype": datatypes[v.dtype],
                "parameters": {"binary_data_size": v.nbytes}} for k, v in tensors.items()],
    "outputs": [{"name": "outputs", "parameters": {"binary_data": True}}],
  }
  header_bytes = json.dumps(header, separators=(',', ':')).encode()
  return header_bytes + b''.join(np.ascontiguousarray(v).tobytes() for v in tensors.values()), len(header_bytes)


def decode_infer_response(body: bytes, header_len: int) -> tuple[dict, np.ndarray]:
  header = json.loads(body[:header_len])
  out = next(o for o in header["outputs"] if o["name"] == "outputs")
  size = out["parameters"]["binary_data_size"]
  # a copy: the parser works in place, and frombuffer over bytes is read-only
  return header, np.frombuffer(body, dtype=np.float32, count=size // 4, offset=header_len).copy()


class Connection:
  """To the server: one frame after the other."""
  def __init__(self, target: str):
    host, self.port = parse_host(target.strip() or USB_TARGET)
    self.usb = host.lower() == USB_TARGET
    self.host: str | None = None if self.usb else host
    self.server_slices: dict[str, slice] = {}
    self.model_name: str | None = None  # what the server says it runs, e.g. "Cinque Terre Model v2"
    self._input_shapes: dict[str, list[int]] = {}  # the server model's, from its metadata
    self._output_size = 0  # how many numbers it returns, from there as well. 0 if it doesn't say
    self._history = 0  # frames that it has seen, as the server says with every answer
    self._sock: socket.socket | None = None
    self._to_send = memoryview(b"")  # of the request
    self._received = bytearray()  # of the response
    self._seq = 0
    self._sequence_id = random.getrandbits(63)

  def connect(self, timeout: float) -> bool:
    """Blocks until the server answers with its model (it loads and warms it up before it listens), or timeout."""
    deadline = time.monotonic() + timeout
    while True:
      try:
        self._sock = self._connect()
        return True
      except Exception as e:
        if time.monotonic() > deadline:
          cloudlog.exception(f"gpu on lan: no server at {'usb' if self.usb else self.host}:{self.port}: {e}")
          return False
        time.sleep(CONNECT_RETRY_S)

  def request(self, new_img: np.ndarray, desire: np.ndarray, traffic_convention: np.ndarray, action_t: np.ndarray) -> None:
    """Sends it, or what the link takes of it in SEND_S. outputs() sends the rest."""
    assert self._sock is not None and not self._to_send and not self._received
    tensors = {
      "new_img": new_img,
      "desire": desire.astype(np.float32),
      "traffic_convention": traffic_convention.astype(np.float32),
      "action_t": action_t.astype(np.float32),
    }
    # a model bundle may lay out the same inputs differently, e.g. desire (1, 8) vs (8,)
    for name, shape in self._input_shapes.items():
      if name in tensors:
        tensors[name] = tensors[name].reshape(shape)
    body, header_len = encode_infer_request(self._seq, self._sequence_id, self._seq == 0, tensors)
    self._seq += 1
    head = (f"POST /v2/models/{MODEL_NAME}/infer HTTP/1.1\r\nHost: {self.host}:{self.port}\r\nContent-Type: application/octet-stream\r\n" +
            f"Inference-Header-Content-Length: {header_len}\r\nContent-Length: {len(body)}\r\n\r\n")
    self._to_send = memoryview(head.encode() + body)
    with contextlib.suppress(TimeoutError):
      self._send(time.monotonic() + SEND_S)

  def outputs(self, deadline: float) -> np.ndarray:
    """The answer to the last request. Raises TimeoutError if it isn't there by then; it can be called again."""
    self._send(deadline)
    status, headers, body = self._read_response(deadline)
    if status != 200 or "inference-header-content-length" not in headers:  # the server leaves the outputs out if they aren't finite
      raise ConnectionError(f"gpu on lan: no outputs: {status} {body[:200]!r}")
    header, outputs = decode_infer_response(body, int(headers["inference-header-content-length"]))
    if header.get("id") != str(self._seq - 1):
      raise ConnectionError(f"gpu on lan: the answer is for frame {header.get('id')}, not {self._seq - 1}")
    if len(outputs) == 0 or (self._output_size and len(outputs) != self._output_size):
      raise RuntimeError(f"gpu on lan: {len(outputs)} model outputs, not {self._output_size}")
    if not np.all(np.isfinite(outputs)):
      raise RuntimeError("gpu on lan: model output not finite")
    history = header.get("parameters", {}).get("history_frames", self._history)
    if history < self._history:  # it starts over without a word, e.g. when others use it and it runs out of sequences
      raise RuntimeError(f"gpu on lan: the server's model has lost its history: {history} frames after {self._history}")
    self._history = history
    return outputs

  def _wait(self, io: Callable[[], T], deadline: float) -> T:
    """A socket call that may take until the deadline. Past it, only what is possible at once."""
    assert self._sock is not None
    self._sock.settimeout(max(0., deadline - time.monotonic()))
    try:
      return io()
    except BlockingIOError as e:
      raise TimeoutError("timed out") from e

  def _send(self, deadline: float) -> None:
    assert self._sock is not None
    while self._to_send:
      self._to_send = self._to_send[self._wait(lambda: cast(socket.socket, self._sock).send(self._to_send), deadline):]

  def _unconfirmed(self) -> int:
    """Bytes of the request that the server hasn't confirmed to have, or 0 if the system can't tell."""
    assert self._sock is not None
    try:
      if sys.platform == 'darwin':
        return self._sock.getsockopt(socket.SOL_SOCKET, 0x1024)  # SO_NWRITE
      return struct.unpack('i', fcntl.ioctl(self._sock, 0x5411, bytes(4)))[0]  # SIOCOUTQ
    except Exception:  # it only makes the answer come sooner: whatever goes wrong with it, the big model drives on
      return 0

  def _wait_until_under_way(self, deadline: float) -> None:
    """Sleeps for .2 ms at least, and until the server has confirmed UNDER_WAY. The kernel begins to send on modeld's core, but not while a
    real-time process like modeld is busy there. Once it has begun, the rest leaves from the core that serves the adapter. When modeld went on
    without sleeping, answers took about 6 ms longer on the road."""
    left = self._unconfirmed()
    while True:
      time.sleep(.0002)
      if time.monotonic() >= deadline or self._unconfirmed() <= max(0, left - UNDER_WAY):
        break

  def _read_response(self, deadline: float) -> tuple[int, dict[str, str], bytes]:
    buf = self._received
    while True:
      if (end := buf.find(b"\r\n\r\n")) >= 0:
        status, *lines = buf[:end].decode("latin-1").split("\r\n")
        headers = {k.strip().lower(): v.strip() for k, _, v in (line.partition(":") for line in lines)}
        total = end + 4 + int(headers["content-length"])
        if len(buf) >= total:
          body = bytes(buf[end + 4:total])
          del buf[:total]
          return int(status.split()[1]), headers, body
      data = self._wait(lambda: cast(socket.socket, self._sock).recv(1 << 18), deadline)
      if not data:
        raise ConnectionError("the server closed the connection")
      buf += data

  def _resolve(self) -> str:
    if self.host is not None and not self.usb:
      return self.host
    # the link itself is brought up from settings (UsbNetworkEnabled), not from modeld
    peer = usb_network.peer_address()
    if peer is None:
      raise ConnectionError("no laptop on the USB network")
    self.host = peer
    return peer

  def _connect(self) -> socket.socket:
    conn = http.client.HTTPConnection(self._resolve(), self.port, timeout=TIMEOUT_S)
    conn.request("GET", "/v2/health/ready")
    resp = conn.getresponse()
    resp.read()
    if resp.status != 200:
      raise ConnectionError(f"server not ready: {resp.status}")
    conn.request("GET", f"/v2/models/{MODEL_NAME}")
    meta = json.loads(conn.getresponse().read())
    slices = json.loads(meta["parameters"]["output_slices"])
    self.server_slices = {k: slice(*v) for k, v in slices.items()}
    self.model_name = meta["parameters"].get("model_name")
    self._input_shapes = {i["name"]: i["shape"] for i in meta.get("inputs", [])}
    shape = next((o["shape"] for o in meta.get("outputs", []) if o["name"] == "outputs"), [0])
    self._output_size = max(0, math.prod(shape))  # some servers have a -1 in it
    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    cloudlog.warning(f"gpu on lan: connected to {self.host}:{self.port}, model {meta['parameters'].get('model_checkpoint')}")
    return conn.sock


class OnDeviceModel:
  """modeld's on-device model once more, for GpuOnLan: with a history of its own, and from the image modeld has warped already."""
  def __init__(self):
    from tinygrad.codegen.compile import lower_and_compile
    from tinygrad.dtype import dtypes
    from tinygrad.helpers import round_up
    from tinygrad.tensor import Tensor
    from openpilot.selfdrive.modeld.helpers import load_oob, modeld_pkl_path
    from openpilot.selfdrive.modeld.modeld import compile_copy, input_view  # which imports this module

    jits = load_oob(modeld_pkl_path(False))
    self.output_slices: dict[str, slice] = pickle.loads(base64.b64decode(jits['metadata']['metadata']['output_slices']))
    self._run = jits['run']
    self._run.captured._linear = lower_and_compile(self._run.captured._linear)
    self._outputs = {name: Tensor(np.zeros(shape, dtype=dtype), device=device).realize() for name, (shape, dtype, device) in jits['output_specs'].items()}
    self._states = {name: f'next_{name}' for name in jits['input_specs'] if f'next_{name}' in self._outputs}
    self._inputs = {name: Tensor(np.zeros(shape, dtype=dtype), device=device).realize()
                    for name, (shape, dtype, device) in jits['input_specs'].items() if name in self._states}
    # what comes with every frame, in one upload
    given = {name: spec for name, spec in jits['input_specs'].items() if name not in self._states}
    size = {name: round_up(math.prod(shape) * np.dtype(dtype).itemsize, 128) for name, (shape, dtype, _) in given.items()}
    host = np.zeros(sum(size.values()), dtype=np.uint8)
    device = Tensor(host, device='NPY').to(given['new_img'][2])
    self._upload = compile_copy(device)
    self._upload()
    self._given, offset = {}, 0
    for name, (shape, dtype, _) in given.items():
      self._given[name] = np.ndarray(shape, dtype=dtype, buffer=host, offset=offset)
      self._inputs[name] = input_view(device._buffer(), shape, dtypes.uint8 if np.dtype(dtype) == np.uint8 else dtypes.float32, offset)
      offset += size[name]
    self._download = compile_copy(self._outputs['outputs'].to('CPU'))
    self._running = False
    self.start(**self._given)  # the first run takes long
    self.finish()
    for name in self._states:
      self._inputs[name].assign(0).realize()

  def start(self, **given: np.ndarray) -> None:
    """Doesn't wait for the outputs. If nobody asks for them, the next frame does."""
    if self._running:
      self.finish()
    self._running = True
    for name, value in given.items():
      self._given[name][...] = value.reshape(self._given[name].shape)
    self._upload()
    self._run(output_buffers=self._outputs, **self._inputs)

  def finish(self) -> np.ndarray:
    outputs = self._download().numpy()[0].copy()
    self._running = False
    for name, next_name in self._states.items():
      self._inputs[name], self._outputs[next_name] = self._outputs[next_name], self._inputs[name]
    return outputs


class GpuOnLan(Connection):
  """What drives, for modeld: the big model on the server, with the chestnut's fail-safe. After an error, or TIMEOUT_S without an answer, it
  has failed, and the on-device model drives for the rest of the drive (Big Model Failed).

  A chestnut that stalls leaves modeld without outputs until then, and with an on-device model that hasn't seen the road. Here that one runs
  on every frame while the server works, so its history is always current. It drives from the first frame on whose answer takes longer than
  LATE_S, or once the answers take too long on average for modeld to keep up with the camera (KEEP_UP_S), and nothing waits for the server
  until that has been in time for HISTORY_FRAMES in a row. Then its answers are waited for again, KEEP_UP_S at most, and once KEEP_UP_FRAMES in
  a row were there by then, the big model drives from the first frame on for which both ask for about the same, but not within SETTLED_FRAMES
  after a lane change or turn began.
  If they never agree, the on-device model drives on, and only the log says so: GpuOnLanActive stays set while it fills in.
  The big model has failed after SLOW_S or FILL_INS as well. modelV2.big stays set even then.

  modeld_v2's on-device model is another one, which this doesn't have: there infer() waits, and raises when the big model has failed.
  """
  def __init__(self, target: str):
    super().__init__(target)
    self.driving = True  # the big model
    self.failed: Exception | None = None
    self.own: OnDeviceModel | None = None
    self._params = Params()  # kept, because one that goes away waits until it has written to the disk
    self._asked_at: float | None = None  # for the frame that has no answer yet
    self._pace = 0.  # s, what the answers take on average while the big model drives
    self._in_time = 0  # answers in a row that were there before the next frame
    self._fit_at = 0.  # when the big model last drove, or could have
    self._returned_at = -math.inf  # when the big model took over from it again
    self._fill_ins = 0  # in a row, each but the first within SLOW_S after that
    self._filled_in = 0  # frames, this time
    self._apart: list[float] | None = None  # m/s^2, what the models differed in when that was last looked at
    self._since_desire = SETTLED_FRAMES
    self._took, self._frames = np.zeros((LOG_FRAMES, 4)), 0  # what _log_steps() sums up
    self._drove = True
    self._lateral: float | None = None  # what the last frame asked for
    self._fade = 0.

  @property
  def output_slices(self) -> dict[str, slice]:
    """Of what infer() returned."""
    return self.server_slices if self.driving or self.own is None else self.own.output_slices

  def connect(self, timeout: float) -> bool:
    if not super().connect(timeout):
      return False
    if modeld_runs():
      try:
        self.own = OnDeviceModel()
      except Exception:
        cloudlog.exception("gpu on lan: no on-device model to fall back on")
        return False  # modeld has its own
    return True

  def infer(self, new_img: np.ndarray, desire: np.ndarray, traffic_convention: np.ndarray, action_t: np.ndarray) -> np.ndarray:
    """The raw outputs of the model that drives this frame (slice with output_slices)."""
    if self.own is None:
      deadline = time.monotonic() + TIMEOUT_S
      self.request(new_img, desire, traffic_convention, action_t)
      return self.outputs(deadline)

    begin = time.monotonic()
    asked = self._ask(new_img, desire, traffic_convention, action_t)  # first: the server works while the GPU here does
    waits = asked and (self.driving or self._in_time >= HISTORY_FRAMES)
    if asked:
      self._wait_until_under_way(begin + SEND_S if waits else begin)
    sent = time.monotonic()
    self.own.start(new_img=new_img, desire=desire, traffic_convention=traffic_convention, action_t=action_t)
    started, left = time.monotonic(), self._unconfirmed() if asked else 0
    self._since_desire = 0 if np.any(desire) else self._since_desire + 1
    # if nobody waits for it here, _ask() takes the answer with the next frame
    big = self._answer(LATE_S if self.driving else KEEP_UP_S) if waits else None
    if big is not None and (self.driving or self._is_fit()):
      self._fit_at = time.monotonic()
    outputs = big
    if big is None or not self.driving:
      own = self.own.finish()  # not waited for while the big model drives
      self.driving = big is not None and self._can_take_over(big, own)
      if self.driving:
        cloudlog.warning(f"gpu on lan: the big model drives again after {self._filled_in} frames")
        self._returned_at = time.monotonic()
      else:
        outputs = own
    assert outputs is not None
    self._fade_out(outputs)
    if self.driving:
      self._log_steps(left, begin, sent, started, time.monotonic())
    elif self.failed is None:
      self._filled_in += 1
      if self._filled_in % LOG_FRAMES == 0:
        cloudlog.info(f"gpu on lan: the on-device model has filled in for {self._filled_in} frames. The server was in time for the last " +
                      f"{self._in_time}, and the models were apart by {self._apart} m/s^2")
    return outputs

  def _log_steps(self, left: int, *at: float) -> None:
    self._took[self._frames % LOG_FRAMES] = *(np.diff(at) * 1e3), left / 1e3
    self._frames += 1
    if self._frames % LOG_FRAMES == 0:
      mean, longest = self._took.mean(axis=0).round(1).tolist(), self._took.max(axis=0).round(1).tolist()
      cloudlog.info("gpu on lan: ms until a frame is under way, to start the on-device model, and until the answer, and kB that were left to " +
                    f"send in between: {mean}, at most {longest}")

  def _ask(self, *inputs: np.ndarray) -> bool:
    """Whether the server works on this frame. While it owes the answer to an earlier one it doesn't get it."""
    if self.failed is None and not self.driving and time.monotonic() - self._fit_at > SLOW_S:
      self._fail(TimeoutError(f"too slow for {SLOW_S:.0f} s"))
    if self.failed is not None or (self._asked_at is not None and self._answer(0.) is None):
      return False
    self._asked_at = time.monotonic()
    try:
      self.request(*inputs)
      return True
    except Exception as e:
      self._fail(e)
      return False

  def _answer(self, after: float) -> np.ndarray | None:
    """The big model's outputs, unless they take longer than this after the request."""
    asked_at = self._asked_at
    assert asked_at is not None
    try:
      outputs = self.outputs(asked_at + after)
      self._asked_at = None
      self._in_time += 1
      if self.driving:
        self._pace += (time.monotonic() - asked_at - self._pace) / KEEP_UP_FRAMES
        if self._pace > KEEP_UP_S:
          self._late("too slow for the camera")
      return outputs
    except TimeoutError as e:
      if self.driving or after == 0.:
        self._late("late")
      else:  # it is too slow to drive, but may still be there before the next frame: look again in a second
        self._in_time = HISTORY_FRAMES - KEEP_UP_FRAMES
      if self.failed is None and time.monotonic() - asked_at > TIMEOUT_S:
        self._fail(e)
    except Exception as e:
      self._fail(e)
    return None

  def _late(self, what: str) -> None:
    self._in_time = -1  # this answer doesn't count either
    if not self.driving:
      return
    cloudlog.warning(f"gpu on lan: {what}, the on-device model fills in")
    now = time.monotonic()
    self._fill_ins = self._fill_ins + 1 if now - self._returned_at < SLOW_S else 1
    self.driving, self._fit_at, self._pace, self._filled_in = False, now, 0., 0
    if self._fill_ins >= FILL_INS:
      self._fail(TimeoutError(f"{what}, {FILL_INS} times in a row"))

  def _fail(self, error: Exception) -> None:
    cloudlog.error(f"gpu on lan failed, fall back to small: {type(error).__name__}: {error}")
    self.driving, self.failed = False, error
    self._params.put_bool("GpuOnLanActive", False)  # Big Model Failed

  def _is_fit(self) -> bool:
    return self._in_time >= HISTORY_FRAMES + KEEP_UP_FRAMES

  def _can_take_over(self, big: np.ndarray, own: np.ndarray) -> bool:
    assert self.own is not None
    if not self._is_fit() or self._since_desire < SETTLED_FRAMES:  # a desire: the server may have missed how it began
      return False
    if "action" not in self.server_slices or "action" not in self.own.output_slices:
      self._fail(RuntimeError("no way to compare the two models"))  # so it never takes over again
      return False
    big_asks, own_asks = big[self.server_slices["action"]][:2], own[self.own.output_slices["action"]][:2]
    lateral, longitudinal = self._apart = np.abs(big_asks - own_asks).astype(float).round(2).tolist()
    return lateral < LAT_AGREE and longitudinal < LONG_AGREE

  def _fade_out(self, outputs: np.ndarray) -> None:
    """Where the models change, the difference in the lateral acceleration they ask for fades out instead of being a step, up to FADE_MAX."""
    if "action" not in self.output_slices:
      self._lateral = None
      return
    i = self.output_slices["action"].start
    if self.driving != self._drove and self._lateral is not None:
      apart = self._lateral - outputs[i]
      self._fade = float(np.clip(apart, -FADE_MAX, FADE_MAX)) if np.isfinite(apart) else 0.
    outputs[i] += self._fade
    self._fade *= math.exp(-DT_MDL / FADE_S)
    self._drove, self._lateral = self.driving, outputs[i]
