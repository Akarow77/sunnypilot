"""
GPU on LAN: the chestnut's big driving model, on a computer on the local network.

Speaks the KServe v2 / Open Inference Protocol over HTTP with the binary tensor data
extension, and the Triton sequence extension (sequence_id / sequence_start) for the
model's temporal state. The inputs are the driving model's non-state inputs (new_img, desire,
traffic_convention, action_t); the server keeps the state_* tensors, like Triton's implicit
sequence state.

It works like the chestnut: it connects while modeld starts (Big Model Loading), then the big model
drives. After an error or a stall the on-device model drives for the rest of the drive (Big Model
Failed). Unlike the chestnut's it is ready for that, and fills in until a stall counts as one (GpuOnLan).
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
ALMOST_SENT = 64 << 10  # bytes that the server hasn't confirmed yet: what the USB Ethernet adapter's driver has handed over already
LOG_FRAMES = 1200  # a minute

# the fail-safe
LATE_S = 0.1  # the on-device model drives a frame whose answer takes longer: two camera frames. On real drives 1 of 3000 does
SLOW_S = 60.  # a server that is still late by then has failed as well, or one that is in time for as long and can't take over. On a real
              # drive every 12th answer or so was late for 41 s, and then none for 24 minutes
HISTORY_FRAMES = 128  # what the big models look back on
SETTLED_FRAMES = 200  # after a lane change or turn began: they take 10 s at most
LAT_AGREE = 0.3  # m/s^2, what the two models may differ in when the big one drives again
LONG_AGREE = 0.5
FADE_S = 0.3


def parse_host(target: str) -> tuple[str, int]:
  target = target.strip()
  if target.startswith('['):  # [v6]:port
    host, _, port = target[1:].partition(']')
    return host, int(port.lstrip(':') or DEFAULT_PORT)
  if target.count(':') == 1:
    host, port = target.split(':')
    return host, int(port)
  return target, DEFAULT_PORT


def server_model(target: str, timeout: float = 1.0) -> str | None:
  """The model the server runs now, by the name it reports ("" if it reports none), or None if no server answers.
  For the settings between drives: modeld asks for itself when a drive starts."""
  host, port = parse_host(target.strip() or USB_TARGET)
  if host.lower() == USB_TARGET:
    host = usb_network.peer_address()
  if host is None:
    return None
  conn = http.client.HTTPConnection(host, port, timeout=timeout)
  try:
    conn.request("GET", f"/v2/models/{MODEL_NAME}")
    resp = conn.getresponse()
    meta = json.loads(resp.read())
    return (meta["parameters"].get("model_name") or "") if resp.status == 200 else None
  except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
    return None
  finally:
    conn.close()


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
    if status != 200:
      raise ConnectionError(f"gpu on lan: infer failed: {status} {body[:200]!r}")
    header, outputs = decode_infer_response(body, int(headers["inference-header-content-length"]))
    if header.get("id") != str(self._seq - 1):
      raise ConnectionError(f"gpu on lan: the answer is for frame {header.get('id')}, not {self._seq - 1}")
    if len(outputs) == 0 or not np.all(np.isfinite(outputs)):  # the server leaves them out if they aren't
      raise RuntimeError("gpu on lan: model output not finite")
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
    """Bytes of the request that the server hasn't confirmed to have."""
    assert self._sock is not None
    if sys.platform == 'darwin':
      return self._sock.getsockopt(socket.SOL_SOCKET, 0x1024)  # SO_NWRITE
    return struct.unpack('i', fcntl.ioctl(self._sock, 0x5411, bytes(4)))[0]  # SIOCOUTQ

  def _wait_until_sent(self, deadline: float) -> None:
    """Sleeps until the server has almost all of the request. The kernel sends a part of it from the core that modeld holds with real-time
    priority, so it is stuck while modeld works. With that, answers took 6 ms longer on the road."""
    with contextlib.suppress(Exception):  # it only makes the answer come sooner: whatever goes wrong with it, the big model drives on
      while time.monotonic() < deadline and self._unconfirmed() > ALMOST_SENT:
        time.sleep(.0002)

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
  on every frame while the server works, so its history is always current, and it drives from the first frame on whose answer takes longer
  than LATE_S. From then on nothing waits for the server. If that catches up before TIMEOUT_S, the big model drives again once it has seen
  HISTORY_FRAMES without a gap and both ask for about the same. If it is still late after SLOW_S, it has failed too. modeld can't tell:
  modelV2.big stays set.

  modeld_v2's on-device model is another one, which this doesn't have: there infer() waits, and raises when the big model has failed.
  """
  def __init__(self, target: str):
    super().__init__(target)
    self.driving = True  # the big model
    self.failed: Exception | None = None
    self.own: OnDeviceModel | None = None
    self._late_since = 0.
    self._asked_at: float | None = None  # for the frame that has no answer yet
    self._in_time = 0  # answers that were there before the next frame, in a row
    self._since_desire = SETTLED_FRAMES
    self._took, self._frames = np.zeros((LOG_FRAMES, 3)), 0  # ms, the steps of each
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
    if asked and self.driving:
      self._wait_until_sent(begin + SEND_S)
    sent = time.monotonic()
    self.own.start(new_img=new_img, desire=desire, traffic_convention=traffic_convention, action_t=action_t)
    started = time.monotonic()
    self._since_desire = 0 if np.any(desire) else self._since_desire + 1
    # while the on-device model drives, nobody waits for the server until it has caught up: _ask() takes the answer with the next frame
    big = self._answer(LATE_S) if asked and (self.driving or self._caught_up()) else None
    outputs = big
    if big is None or not self.driving:
      own = self.own.finish()  # not waited for while the big model drives
      self.driving = big is not None and self._agree(big, own)
      if not self.driving:
        outputs = own
    assert outputs is not None
    self._fade_out(outputs)
    if self.driving:
      self._log_steps(begin, sent, started, time.monotonic())
    return outputs

  def _log_steps(self, *at: float) -> None:
    self._took[self._frames % LOG_FRAMES] = np.diff(at) * 1e3
    self._frames += 1
    if self._frames % LOG_FRAMES == 0:
      mean, longest = self._took.mean(axis=0).round(1).tolist(), self._took.max(axis=0).round(1).tolist()
      cloudlog.info(f"gpu on lan: ms to send a frame, start the on-device model and get the answer: {mean}, at most {longest}")

  def _ask(self, *inputs: np.ndarray) -> bool:
    """Whether the server works on this frame. While it owes the answer to an earlier one it doesn't get it."""
    catching_up = 0 < self._in_time < SLOW_S / DT_MDL
    if self.failed is None and not self.driving and not catching_up and time.monotonic() - self._late_since > SLOW_S:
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
      return outputs
    except TimeoutError as e:
      if self.driving:
        cloudlog.warning("gpu on lan: late, the on-device model fills in")
        self.driving, self._late_since = False, time.monotonic()
      self._in_time = -1  # this answer doesn't count either
      if time.monotonic() - asked_at > TIMEOUT_S:
        self._fail(e)
    except Exception as e:
      self._fail(e)
    return None

  def _fail(self, error: Exception) -> None:
    cloudlog.error(f"gpu on lan failed, fall back to small: {type(error).__name__}: {error}")
    self.driving, self.failed = False, error
    Params().put_bool("GpuOnLanActive", False)  # Big Model Failed

  def _caught_up(self) -> bool:
    # not during a lane change or turn: the server may have missed how it began
    return self._in_time >= HISTORY_FRAMES and self._since_desire >= SETTLED_FRAMES

  def _agree(self, big: np.ndarray, own: np.ndarray) -> bool:
    assert self.own is not None
    if "action" not in self.server_slices or "action" not in self.own.output_slices:
      return False
    lateral, longitudinal = np.abs(big[self.server_slices["action"]][:2] - own[self.own.output_slices["action"]][:2])
    return bool(lateral < LAT_AGREE and longitudinal < LONG_AGREE)

  def _fade_out(self, outputs: np.ndarray) -> None:
    """Where the models change, the difference in the lateral acceleration they ask for fades out instead of being a step."""
    if "action" not in self.output_slices:
      self._lateral = None
      return
    i = self.output_slices["action"].start
    if self.driving != self._drove and self._lateral is not None:
      self._fade = self._lateral - outputs[i]
    outputs[i] += self._fade
    self._fade *= math.exp(-DT_MDL / FADE_S)
    self._drove, self._lateral = self.driving, outputs[i]
