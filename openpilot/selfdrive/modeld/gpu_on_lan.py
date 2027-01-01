"""
GPU on LAN: the chestnut's big driving model, on a computer on the local network.

Speaks the KServe v2 / Open Inference Protocol over HTTP with the binary tensor data
extension, and the Triton sequence extension (sequence_id / sequence_start) for the
model's temporal state. The inputs are the driving model's non-state inputs (new_img, desire,
traffic_convention, action_t); the server keeps the state_* tensors, like Triton's implicit
sequence state.

It works like the chestnut: it connects while modeld starts (Big Model Loading), then the big model
drives. After an error or 3 s without an answer the on-device model drives for the rest of the drive
(Big Model Failed). With either runner a local model processes every frame and fills in for late answers.
"""
import base64
import contextlib
import fcntl
import http.client
import itertools
import json
import math
import pickle
import random
import socket
import struct
import sys
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar, cast

import numpy as np

from openpilot.cereal import custom
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.system.hardware import usb_network

if TYPE_CHECKING:
  from tinygrad import Tensor
  from openpilot.sunnypilot.modeld_v2.model_adapters import NativeTinygradAdapter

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
MAX_REPLY_BYTES = 1 << 20  # one prediction is about 8 KiB. Bound incomplete HTTP headers and bodies, too.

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


def encode_infer_request(seq: int, sequence_id: int, start: bool, tensors: dict[str, np.ndarray],
                         clear_turn_desire: bool = False) -> tuple[bytes, int]:
  datatypes = {np.dtype(np.uint8): "UINT8", np.dtype(np.float32): "FP32"}
  parameters = {"sequence_id": sequence_id, "sequence_start": start, "sequence_end": False}
  if clear_turn_desire:
    parameters["clear_turn_desire"] = True
  header = {
    "id": str(seq),
    "parameters": parameters,
    "inputs": [{"name": k, "shape": list(v.shape), "datatype": datatypes[v.dtype],
                "parameters": {"binary_data_size": v.nbytes}} for k, v in tensors.items()],
    "outputs": [{"name": "outputs", "parameters": {"binary_data": True}}],
  }
  header_bytes = json.dumps(header, separators=(',', ':')).encode()
  return header_bytes + b''.join(np.ascontiguousarray(v).tobytes() for v in tensors.values()), len(header_bytes)


def decode_infer_response(body: bytes, header_len: int) -> tuple[dict, np.ndarray]:
  if not 0 < header_len < len(body):
    raise ValueError("gpu on lan: invalid inference header length")
  header = json.loads(body[:header_len])
  # Only one FP32 tensor was requested. Do not interpret bytes from a
  # different layout, or a server-reported fault, as a driving prediction.
  out, = header["outputs"]
  if out["name"] != "outputs" or out.get("datatype", "FP32") != "FP32" or header.get("parameters", {}).get("non_finite", False) is not False:
    raise ValueError("gpu on lan: invalid model response")
  size = out["parameters"]["binary_data_size"]
  if type(size) is not int or size <= 0 or size % 4 or header_len + size != len(body):
    raise ValueError("gpu on lan: invalid output length")
  if "shape" in out and out["shape"] not in ([1, size // 4], [size // 4]):
    raise ValueError("gpu on lan: invalid output shape")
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
    self._model_info: dict = {}
    self.server_clears_turns = False
    self._clear_remote = False  # latched until a request actually goes into the send buffer
    self._history = 0  # frames that it has seen, as the server says with every answer
    self._sock: socket.socket | None = None
    self._to_send = memoryview(b"")  # of the request
    self._overlap_send = False
    self._send_until = 0.  # absolute end of this request's initial send budget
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
        if time.monotonic() + CONNECT_RETRY_S >= deadline:
          cloudlog.exception(f"gpu on lan: no server at {'usb' if self.usb else self.host}:{self.port}: {e}")
          return False
        time.sleep(CONNECT_RETRY_S)

  def close(self) -> None:
    sock, self._sock = self._sock, None
    self._received.clear()
    self._to_send = memoryview(b"")
    self._clear_remote = False
    if sock is not None:
      with contextlib.suppress(OSError):
        sock.close()

  def request(self, new_img: np.ndarray, desire: np.ndarray, traffic_convention: np.ndarray, action_t: np.ndarray) -> None:
    """Start one request. C1.1 defers waiting for writable space until after the local GPU submission."""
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
    body, header_len = encode_infer_request(self._seq, self._sequence_id, self._seq == 0, tensors, self._clear_remote and self.server_clears_turns)
    self._seq += 1
    head = (f"POST /v2/models/{MODEL_NAME}/infer HTTP/1.1\r\nHost: {self.host}:{self.port}\r\nContent-Type: application/octet-stream\r\n" +
            f"Inference-Header-Content-Length: {header_len}\r\nContent-Length: {len(body)}\r\n\r\n")
    self._to_send = memoryview(head.encode() + body)
    self._clear_remote = False
    self._send_until = time.monotonic() + SEND_S
    with contextlib.suppress(TimeoutError):
      if self._overlap_send:
        self._send_once(0.)  # one nonblocking write, even if only part fits
      else:
        self._send(self._send_until)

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
    if "action" in self.server_slices and outputs[self.server_slices["action"]].size < 2:
      raise ValueError("gpu on lan: incomplete driving action")
    if not np.all(np.isfinite(outputs)):
      raise RuntimeError("gpu on lan: model output not finite")
    history = header.get("parameters", {}).get("history_frames", self._history)
    if type(history) is not int or history < self._history:  # the app may have evicted this sequence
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

  def _send_once(self, deadline: float) -> None:
    sent = self._wait(lambda: cast(socket.socket, self._sock).send(self._to_send), deadline)
    if sent == 0:
      raise ConnectionError("the server closed the connection during a request")
    self._to_send = self._to_send[sent:]

  def _send(self, deadline: float) -> None:
    assert self._sock is not None
    while self._to_send:
      self._send_once(deadline)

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
      if len(buf) > MAX_REPLY_BYTES:
        raise ConnectionError("gpu on lan: oversized response")
      if (end := buf.find(b"\r\n\r\n")) >= 0:
        status, *lines = buf[:end].decode("latin-1").split("\r\n")
        headers = {k.strip().lower(): v.strip() for k, _, v in (line.partition(":") for line in lines)}
        total = end + 4 + int(headers["content-length"])
        # Only one request can be in flight. Extra bytes cannot be for another requested frame.
        if not end + 4 < total <= MAX_REPLY_BYTES or len(buf) > total:
          raise ConnectionError("gpu on lan: unexpected response length")
        if len(buf) == total:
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
    try:
      return self._handshake(conn)
    except Exception:
      conn.close()
      raise

  def _handshake(self, conn: http.client.HTTPConnection) -> socket.socket:
    conn.request("GET", "/v2/health/ready")
    resp = conn.getresponse()
    resp.read()
    if resp.status != 200:
      raise ConnectionError(f"server not ready: {resp.status}")
    conn.request("GET", f"/v2/models/{MODEL_NAME}")
    desc = conn.getresponse()
    if desc.status != 200:
      raise ConnectionError(f"server model unavailable: {desc.status}")
    meta = json.loads(desc.read())
    slices = json.loads(meta["parameters"]["output_slices"])
    self.server_slices = {k: slice(*v) for k, v in slices.items()}
    self.model_name = meta["parameters"].get("model_name")
    self._model_info = meta
    self.server_clears_turns = meta["parameters"].get("clear_turn_desire") is True
    self._input_shapes = {i["name"]: i["shape"] for i in meta.get("inputs", [])}
    shape = next((o["shape"] for o in meta.get("outputs", []) if o["name"] == "outputs"), [0])
    self._output_size = max(0, math.prod(shape))  # some servers have a -1 in it
    if conn.sock is None:
      raise ConnectionError("server closed the connection during setup")
    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    cloudlog.warning(f"gpu on lan: connected to {self.host}:{self.port}, model {meta['parameters'].get('model_checkpoint')}, " +
                     f"clear_turn_desire={self.server_clears_turns}")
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
    if not np.isfinite(outputs).all():
      raise RuntimeError("gpu on lan: standby model output not finite")
    self._running = False
    for name, next_name in self._states.items():
      self._inputs[name], self._outputs[next_name] = self._outputs[next_name], self._inputs[name]
    return outputs


class NativeV2Standby:
  """Use the current native V2 adapter. ModelState.run has already copied this frame and all host inputs."""
  def __init__(self, adapter: "NativeTinygradAdapter"):
    if not adapter.is_native or adapter.chestnut:
      raise ValueError("LAN standby requires a native on-device V2 model")
    self.adapter = adapter
    self.output_slices: dict[str, slice] = adapter.vision_output_slices
    self.size = int(math.prod(adapter.outputs["outputs"].shape))
    self._pending: Tensor | None = None
    self._result: np.ndarray | None = None
    # Host-side feedback would otherwise be fed by the remote model. Native queues
    # are private to the local adapter, including on frames the server wins.
    if {"prev_feat", "prev_desired_curv"}.intersection(adapter.numpy_inputs):
      raise ValueError("V2 model requires external recurrent inputs")
    if tuple(adapter.input_specs["new_img"][0]) != (2, 6, 128, 256) or np.dtype(adapter.input_specs["new_img"][1]) != np.uint8:
      raise ValueError("incompatible local V2 image input")
    self.check_slices(self.output_slices, self.size)

  @staticmethod
  def check_slices(slices: dict[str, slice], size: int) -> None:
    # The V2 parser consumes the means and log stds of both action values.
    # Check the actual post-warp layout, not a model name or fixed offsets.
    required = {"lane_lines": 528, "lane_lines_prob": 8, "road_edges": 264, "meta": 55, "desire_pred": 32, "pose": 12,
                "wide_from_device_euler": 6, "road_transform": 12, "plan": 990, "lead_prob": 3, "desire_state": 8, "action": 4}
    if not 0 < size <= MAX_REPLY_BYTES // 4 or not (required.keys() | {"lead"}) <= slices.keys():
      raise ValueError("incomplete V2 model outputs")
    spans = []
    for name, part in slices.items():
      if part.step not in (None, 1) or type(part.start) is not int or type(part.stop) is not int or not 0 <= part.start < part.stop <= size:
        raise ValueError(f"bad V2 output bounds: {name}")
      n = part.stop - part.start
      if (name in required and required[name] != n) or (name == "lead" and n not in (102, 144)):
        raise ValueError(f"bad V2 output width: {name}")
      spans.append((part.start, part.stop))
    spans.sort()
    if any(end > start for (_, end), (start, _) in itertools.pairwise(spans)):
      raise ValueError("overlapping V2 outputs")

  def enqueue(self) -> None:
    # The QCOM graph reads the original camera buffers. Keep ownership of them
    # and the recurrent queues on modeld's thread until collect() completes.
    if self._pending is not None:
      raise RuntimeError("V2 standby is still using the previous frame")
    self._result = None
    self._pending = self.adapter.run()
    if self._pending is None:
      raise RuntimeError("V2 standby submission returned no tensor")

  def collect(self) -> None:
    raw, self._pending = self._pending, None
    if raw is None:
      return
    try:
      out = raw.numpy().flatten()
      if out.size != self.size or out.dtype != np.float32 or not np.isfinite(out).all():
        raise RuntimeError("invalid V2 standby output")
      self._result = out
    except Exception:
      # NativeTinygradAdapter.run swaps the input/output queues after enqueue.
      # Keep the last good history on a failed download or non-finite result.
      for name, nxt in self.adapter.state_pairs.items():
        inputs, outputs = self.adapter.input_queues, self.adapter.outputs
        inputs[name], outputs[nxt] = outputs[nxt], inputs[name]
      raise

  def start(self, **_given: np.ndarray) -> None:
    self.enqueue()
    self.collect()

  def finish(self) -> np.ndarray:
    self.collect()
    result, self._result = self._result, None
    if result is None:
      raise RuntimeError("no current V2 standby result")
    return result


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
  The big model has failed after SLOW_S or FILL_INS as well. V2 reports the actual source for each frame.
  """
  def __init__(self, target: str):
    super().__init__(target)
    self.driving = True  # the big model
    self.failed: Exception | None = None
    self.own: OnDeviceModel | NativeV2Standby | None = None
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

  def connect(self, timeout: float, *, v2_adapter: "NativeTinygradAdapter | None" = None, v2_model: str | None = None) -> bool:
    if self.failed is not None or self._sock is not None:
      return False
    self._overlap_send = v2_adapter is not None and v2_model == "C1.1"
    try:
      if v2_adapter is not None:
        self.own = NativeV2Standby(v2_adapter)
      elif not modeld_runs():
        raise ValueError("V2 cannot use LAN without its local adapter")
      if not super().connect(timeout):
        self.own = None
        return False
      if v2_adapter is None:
        self.own = OnDeviceModel()
      else:
        NativeV2Standby.check_slices(self.server_slices, self._output_size)
        expected = {"new_img": (2, 6, 128, 256), "desire": (8,), "traffic_convention": (2,), "action_t": (2,)}
        if self._input_shapes.keys() != expected.keys() or len(self._model_info["inputs"]) != len(expected):
          raise ValueError("incompatible LAN input names")
        for spec in self._model_info["inputs"]:
          name = spec["name"]
          shape = expected[name]
          if spec["datatype"] != ("UINT8" if name == "new_img" else "FP32") or tuple(spec["shape"]) not in (shape, (1, *shape)):
            raise ValueError(f"incompatible LAN input: {name}")
        output, = self._model_info["outputs"]
        if output["name"] != "outputs" or output["datatype"] != "FP32" or output["shape"] not in ([1, self._output_size], [self._output_size]):
          raise ValueError("incompatible LAN output")
    except Exception:
      self.close()
      self.own = None
      cloudlog.exception("gpu on lan: incompatible model or unavailable standby, staying local")
      return False
    return True

  def infer_v2(self, desire: np.ndarray, traffic_convention: np.ndarray, action_t: np.ndarray, *,
               clear_turn: bool, turning: bool) -> tuple[np.ndarray, dict[str, slice]]:
    """The selected V2 tensor and its own layout. V2 still parses it and applies Blendful exactly once."""
    if not isinstance(self.own, NativeV2Standby):
      raise RuntimeError("V2 standby was not initialized")
    if self.failed is None:
      # V2 decides when the chosen output has finished a turn. A skipped request
      # keeps that decision pending unless the driver has begun a new turn.
      if clear_turn:
        self._clear_remote = self.server_clears_turns
      elif turning or desire.flat[1] or desire.flat[2]:
        self._clear_remote = False
      try:
        image = self.own.adapter.warp().numpy()
        if image.dtype != np.uint8 or image.shape != (2, 6, 128, 256):
          raise ValueError("invalid V2 LAN warp")
      except Exception as e:
        self._fail(e)
      else:
        return self.infer(image, desire, traffic_convention, action_t), self.output_slices

    # An unrecoverable LAN failure is terminal for this drive. Don't even run
    # the extra warp. Keep the original handover fade on subsequent local frames.
    self.own.start()
    local = self.own.finish()
    self._fade_out(local)
    return local, self.own.output_slices

  def infer(self, new_img: np.ndarray, desire: np.ndarray, traffic_convention: np.ndarray, action_t: np.ndarray) -> np.ndarray:
    """The raw outputs of the model that drives this frame (slice with output_slices)."""
    if self.own is None:
      raise RuntimeError("gpu on lan: missing local standby")

    begin = time.monotonic()
    asked = self._ask(new_img, desire, traffic_convention, action_t)  # first: the server works while the GPU here does
    waits = asked and (self.driving or self._in_time >= HISTORY_FRAMES)
    native = self.own if isinstance(self.own, NativeV2Standby) else None
    if native is not None:
      # Submit before waiting for TCP progress. A partial request can finish
      # and the reply can be decoded while QCOM is executing this same frame.
      sent = time.monotonic()
      native.enqueue()
    try:
      if asked and (native is None or not waits):
        self._wait_until_under_way(begin + SEND_S if waits else begin)
      if asked and not waits and self._overlap_send and self._to_send:
        # While rebuilding history we don't call _answer on this frame. Give
        # the tail the remainder of SEND_S now, while the local graph runs.
        try:
          self._send(self._send_until)
        except TimeoutError:
          pass  # the next poll continues the same request
        except OSError as e:
          self._fail(e)
          asked = False
      if native is None:
        sent = time.monotonic()
        self.own.start(new_img=new_img, desire=desire, traffic_convention=traffic_convention, action_t=action_t)
      started, left = time.monotonic(), self._unconfirmed() if asked else 0
      self._since_desire = 0 if np.any(desire) else self._since_desire + 1
      # If nobody waits here, _ask() takes the answer with the next frame.
      big = self._answer(LATE_S if self.driving else KEEP_UP_S) if waits else None
    finally:
      # This also drains a submission on timeout, invalid reply or disconnect.
      if native is not None:
        native.collect()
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
      if isinstance(self.own, NativeV2Standby):
        cloudlog.info(f"gpu on lan: V2 initial send, GPU submit, receive + readback (ms), queued kB: {mean}, at most {longest}")
      else:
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
    except TimeoutError as e:
      self._missed_deadline(asked_at, after, e)
      return None
    except Exception as e:
      self._fail(e)
      return None

    # Read back and validate the local frame before crediting a timely reply.
    # The original clock includes BOTH operations even when they overlap.
    if after and isinstance(self.own, NativeV2Standby):
      self.own.collect()
    elapsed = time.monotonic() - asked_at
    if elapsed >= TIMEOUT_S or (after and elapsed > after):
      self._missed_deadline(asked_at, after, TimeoutError("model answer missed its deadline"))
      return None
    self._in_time += 1
    if self.driving:
      self._pace += (elapsed - self._pace) / KEEP_UP_FRAMES
      if self._pace > KEEP_UP_S:
        self._late("too slow for the camera")
    return outputs

  def _missed_deadline(self, asked_at: float, after: float, error: TimeoutError) -> None:
    if self.driving or after == 0.:
      self._late("late")
    else:
      self._in_time = HISTORY_FRAMES - KEEP_UP_FRAMES
    if self.failed is None and time.monotonic() - asked_at >= TIMEOUT_S:
      self._fail(error)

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
    if self.failed is not None:
      return
    # Terminal until modeld starts another drive. Keep the current on-device
    # history but retire the connection, including any partially sent frame.
    self.driving, self.failed, self._asked_at = False, error.with_traceback(None), None
    self._params.put_bool("GpuOnLanActive", False)  # Big Model Failed
    self.close()
    cloudlog.error(f"gpu on lan failed, fall back to small: {type(error).__name__}: {error}")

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
