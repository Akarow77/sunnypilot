import http.server
import itertools
import json
import socket
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld.gpu_on_lan import parse_host, encode_infer_request, decode_infer_response, DEFAULT_PORT


class TestGpuOnLan(OpenpilotTestCase):
  def test_model_dispatch_preserves_local_copy_and_remote_slices(self):
    from openpilot.selfdrive.modeld.modeld import ModelState

    model = object.__new__(ModelState)
    model.vision_input_names = ['img', 'big_img']
    model.frame_copy_size = 12
    model.frames = np.zeros((2, 12), dtype=np.uint8)
    model.npy = {name: np.zeros(shape, dtype=np.float32) for name, shape in
                 {'tfm': (2, 3, 3), 'desire': (8,), 'traffic_convention': (2,), 'action_t': (2,)}.items()}
    model.prev_desire = np.zeros(8, dtype=np.float32)
    current, following = object(), object()
    model.state_pairs = {'state': 'next_state'}
    model.input_queues, model.warp_inputs, model.outputs = {'state': current}, {}, {'next_state': following}
    model.chestnut = False
    model.output_slices = {'test': slice(0, 2)}
    events = []
    warped = object()
    model.copy_inputs = Mock(side_effect=lambda: events.append('copy_inputs'))
    model.run_warp = Mock(side_effect=lambda: events.append('warp') or warped)
    model.run_model = Mock(side_effect=lambda **_: events.append('model'))
    model.copy_outputs = Mock(side_effect=lambda: events.append('copy_outputs') or
                              SimpleNamespace(numpy=lambda: np.array([[1., 2.]], dtype=np.float32)))
    model.parser = SimpleNamespace(parse_outputs=lambda outputs: outputs)
    frames = {key: np.arange(12, dtype=np.uint8) for key in model.vision_input_names}
    transforms = dict.fromkeys(frames, np.eye(3, dtype=np.float32))
    inputs = {'desire_pulse': np.zeros(8), 'traffic_convention': np.array([1., 0.]), 'action_t': np.array([0.2, 0.3])}
    result = model.run(frames, transforms, inputs, lambda: events.append('enqueued'))
    np.testing.assert_array_equal(result['test'], [[1., 2.]])
    assert events == ['copy_inputs', 'warp', 'model', 'enqueued', 'copy_outputs']
    assert model.input_queues['state'] is following and model.outputs['next_state'] is current

    events.clear()
    def remote():
      assert model.input_queues['new_img'] is warped
      events.append('remote')
      return np.array([8., 9., 10.]), {'test': slice(1, 3)}
    result = model.run(frames, transforms, inputs, remote=remote)
    np.testing.assert_array_equal(result['test'], [[9., 10.]])
    assert events == ['copy_inputs', 'warp', 'remote']
    assert model.input_queues['state'] is following and model.outputs['next_state'] is current

    # A local frame following LAN fallback resumes with the last local state.
    model.run(frames, transforms, inputs)
    assert model.input_queues['state'] is current and model.outputs['next_state'] is following

  def test_parse_host(self):
    assert parse_host("192.168.43.100") == ("192.168.43.100", DEFAULT_PORT)
    assert parse_host(" mac.local:9000 ") == ("mac.local", 9000)
    assert parse_host("[fe80::1]:8001") == ("fe80::1", 8001)
    assert parse_host("[fe80::1]") == ("fe80::1", DEFAULT_PORT)

  def test_server_model(self):
    from openpilot.selfdrive.modeld.gpu_on_lan import server_model
    reply = [200, b'{"parameters": {"model_name": "Springbock Model", "output_slices": "{}"}}']

    class Handler(http.server.BaseHTTPRequestHandler):
      def do_GET(self):
        assert self.path == "/v2/models/driving_policy"
        self.send_response(reply[0])
        self.end_headers()
        self.wfile.write(reply[1])

      def log_message(self, *_):
        pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    target = f"127.0.0.1:{server.server_port}"
    assert server_model(target) == "Springbock Model"
    reply[1] = b'{"parameters": {}}'
    assert server_model(target) == ""  # it answers, without a name
    for reply[0], reply[1] in ((503, b'{"parameters": {"model_name": "x"}}'), (200, b"not json"), (200, b"[]")):
      assert server_model(target) is None
    server.shutdown()
    server.server_close()
    assert server_model(target, timeout=.2) is None

  def test_request_layout(self):
    tensors = {"img": np.arange(12, dtype=np.uint8).reshape(1, 3, 4), "action_t": np.array([[0.25, 0.5]], dtype=np.float32)}
    body, header_len = encode_infer_request(5, 42, True, tensors)
    header = json.loads(body[:header_len])
    assert header["id"] == "5"
    assert header["parameters"] == {"sequence_id": 42, "sequence_start": True, "sequence_end": False}
    assert [(i["name"], i["datatype"], i["shape"], i["parameters"]["binary_data_size"]) for i in header["inputs"]] == \
      [("img", "UINT8", [1, 3, 4], 12), ("action_t", "FP32", [1, 2], 8)]
    assert body[header_len:header_len + 12] == bytes(range(12))
    assert np.frombuffer(body[header_len + 12:], dtype=np.float32).tolist() == [0.25, 0.5]

  def test_decode_response(self):
    outputs = np.array([1., 2., 3.], dtype=np.float32)
    header = json.dumps({"model_name": "driving_policy", "parameters": {"sequence_warm": True},
                         "outputs": [{"name": "outputs", "shape": [1, 3], "datatype": "FP32",
                                      "parameters": {"binary_data_size": 12}}]}).encode()
    parsed_header, parsed = decode_infer_response(header + outputs.tobytes(), len(header))
    assert parsed_header["parameters"]["sequence_warm"]
    np.testing.assert_array_equal(parsed, outputs)

  def test_usb_target(self):
    from openpilot.selfdrive.modeld.gpu_on_lan import GpuOnLan
    for target, usb, host, port in (("", True, None, DEFAULT_PORT), ("usb", True, None, DEFAULT_PORT),
                                    ("USB:9000", True, None, 9000), ("10.0.0.2:8001", False, "10.0.0.2", 8001)):
      c = GpuOnLan(target)
      assert (c.usb, c.host, c.port) == (usb, host, port), target

  def test_decoded_outputs_writable(self):
    outputs = np.ones(2, dtype=np.float32)
    header = json.dumps({"outputs": [{"name": "outputs", "parameters": {"binary_data_size": outputs.nbytes}}]}).encode()
    _, decoded = decode_infer_response(header + outputs.tobytes(), len(header))
    decoded -= 1  # the parser's softmax does this


class Server:
  """Answers what modeld sends over a real connection. `behave` is called with the number of each frame when its answer is ready."""
  def __init__(self, behave=lambda n, send: send(0)):
    self.frames = []
    self.sock = socket.create_server(("127.0.0.1", 0))
    self.target = f"127.0.0.1:{self.sock.getsockname()[1]}"
    self.behave = behave
    self.reading = threading.Event()
    self.reading.set()
    threading.Thread(target=self._serve, daemon=True).start()

  @staticmethod
  def answer_id(request_id):
    return request_id

  @staticmethod
  def outputs(n):
    return np.array([n, 0.], dtype=np.float32)  # the lateral and longitudinal acceleration it asks for

  @staticmethod
  def _reply(headers, body):
    return ("HTTP/1.1 200 OK\r\n" + "".join(f"{k}: {v}\r\n" for k, v in {**headers, "Content-Length": len(body)}.items()) + "\r\n").encode() + body

  def _serve(self):
    self.conn = self.sock.accept()[0]
    self.conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 16)
    f = self.conn.makefile("rb")
    try:
      while (self.reading.wait() or True) and (line := f.readline()):
        headers = {}
        while (h := f.readline().decode().strip()):
          k, _, v = h.partition(":")
          headers[k.lower()] = v.strip()
        body = f.read(int(headers.get("content-length", 0)))
        if line.startswith(b"GET"):
          meta = {"parameters": {"output_slices": json.dumps({"action": [0, 2]}), "model_name": "Big"}, "inputs": [{"name": "desire", "shape": [8]}]}
          self.conn.sendall(self._reply({}, json.dumps(meta).encode()))
          continue
        request = json.loads(body[:int(headers["inference-header-content-length"])])
        self.frames.append((int(request["id"]), request["parameters"]["sequence_start"]))
        outputs = self.outputs(int(request["id"]))
        head = json.dumps({"id": self.answer_id(request["id"]), "outputs": [{"name": "outputs", "parameters": {"binary_data_size": outputs.nbytes}}]}).encode()
        reply = self._reply({"Inference-Header-Content-Length": len(head)}, head + outputs.tobytes())

        def send(wait, first=0, reply=reply):
          self.conn.sendall(reply[:first])
          time.sleep(wait)
          self.conn.sendall(reply[first:])
        self.behave(int(request["id"]), send)
    except (OSError, ValueError):
      pass
    finally:
      f.close()
      self.conn.close()


OWN = {"action": slice(1, 3)}


class Own:
  """The on-device model: counts its frames, and asks for what `action` says."""
  def __init__(self):
    self.output_slices, self.frames, self.waited, self.action = OWN, 0, 0, (0., 0.)

  def start(self, new_img, desire, traffic_convention, action_t):
    self.frames += 1

  def finish(self):
    self.waited += 1
    return np.array([-1., *self.action], np.float32)


def lan(monkeypatch):
  """A GpuOnLan that a test steps through frame by frame, with limits short enough for one."""
  from openpilot.selfdrive.modeld import gpu_on_lan
  for name, value in {"LATE_S": .05, "TIMEOUT_S": .4, "SLOW_S": 2., "HISTORY_FRAMES": 12, "SETTLED_FRAMES": 20}.items():
    monkeypatch.setattr(gpu_on_lan, name, value)
  monkeypatch.setattr(gpu_on_lan, "OnDeviceModel", Own)
  monkeypatch.setattr(gpu_on_lan, "modeld_runs", lambda: True)
  active = []
  monkeypatch.setattr(gpu_on_lan, "Params", lambda: SimpleNamespace(put_bool=lambda k, v: active.append((k, v))))

  def start(server):
    lan = gpu_on_lan.GpuOnLan(server.target)
    assert lan.connect(1.) and lan.model_name == "Big"
    lan.active = active

    def frame(desire=0):
      """One frame of modeld's: (which model drives, the lateral acceleration it asks for)."""
      begin, pulse = time.monotonic(), np.zeros(8, np.float32)
      pulse[desire] = desire > 0
      outputs = lan.infer(np.zeros((2, 6, 128, 256), np.uint8), pulse, np.zeros((1, 2)), np.zeros((1, 2)))
      assert time.monotonic() - begin < .05 + .03  # whatever happens to the server
      time.sleep(.005)
      return "big" if lan.output_slices == {"action": slice(0, 2)} else "own", outputs[lan.output_slices["action"]][0]

    def until(who, frames=400):
      for n in range(1, frames):
        if frame()[0] == who:
          return n
      raise AssertionError("never")
    return lan, frame, until
  return start


class TestFailSafe(OpenpilotTestCase):
  def test_big_model_drives_from_the_first_frame(self, lan):
    server = Server()
    lan, frame, _ = lan(server)
    assert [frame() for _ in range(20)] == [("big", n) for n in range(20)]
    assert lan.own.frames == 20 and lan.own.waited == 0 and lan.active == []  # the on-device model runs, but nobody waits for it
    assert [start for _, start in server.frames] == [True] + 19 * [False]

  def test_on_device_model_fills_in_until_the_server_has_caught_up(self, lan):
    server = Server(lambda n, send: send(.2, first=60) if n == 5 else send(0))  # stalls in the middle of an answer
    server.outputs = lambda n: np.zeros(2, np.float32)
    lan, _, until = lan(server)
    assert until("own") == 6
    assert until("big") >= 12  # a full history without a gap
    assert lan.failed is None and lan.active == []
    assert [n for n, _ in server.frames] == list(range(len(server.frames)))  # it got none while it owed an answer

  def test_big_model_drives_again_only_where_both_agree(self, lan):
    server = Server(lambda n, send: send(.1) if n == 5 else send(0))
    big = [0., 0.]
    server.outputs = lambda n: np.array(big, np.float32)
    lan, frame, until = lan(server)
    until("own")
    for big[:] in ([.4, 0.], [0., .6]):
      assert all(frame()[0] == "own" for _ in range(20))
    big[:] = [0., 0.]
    assert until("big") <= 2

  def test_big_model_does_not_drive_again_during_a_lane_change(self, lan):
    server = Server(lambda n, send: send(.1) if n == 5 else send(0))
    server.outputs = lambda n: np.zeros(2, np.float32)
    lan, frame, until = lan(server)
    until("own")
    frame(desire=3)
    assert until("big") >= 20

  def test_change_of_models_is_no_step(self, lan):
    server = Server(lambda n, send: send(.1) if n == 5 else send(0))
    server.outputs = lambda n: np.array([1., 0.], np.float32)
    lan, frame, _ = lan(server)
    asked = [frame() for _ in range(40)]
    assert [who for who, _ in asked[:6]] == 5 * ["big"] + ["own"]
    lateral = [a for _, a in asked]
    assert lateral[4] == lateral[5] == 1. and all(b < a for a, b in itertools.pairwise(lateral[5:])) and lateral[-1] < .01

  def test_no_answer_is_a_failure_like_the_chestnuts(self, lan):
    stuck = threading.Event()
    server = Server(lambda n, send: stuck.wait() if n == 5 else send(0))
    lan, frame, until = lan(server)
    until("own")
    begin = time.monotonic()
    while lan.failed is None:
      frame()
    assert isinstance(lan.failed, TimeoutError) and .3 < time.monotonic() - begin < .5
    assert lan.active == [("GpuOnLanActive", False)]  # Big Model Failed
    stuck.set()
    time.sleep(.05)
    assert all(frame()[0] == "own" for _ in range(30)) and len(server.frames) == 6 and len(lan.active) == 1  # for the rest of the drive

  def test_server_that_is_always_late_fails_too(self, lan):
    server = Server(lambda n, send: send(0 if n < 5 else .08))
    lan, frame, until = lan(server)
    until("own")
    begin = time.monotonic()
    while lan.failed is None:
      assert frame()[0] == "own"
    assert 1.9 < time.monotonic() - begin < 2.2

  def test_on_device_model_starts_once_the_frame_is_sent(self, lan, monkeypatch):
    from openpilot.selfdrive.modeld import gpu_on_lan
    server = Server(lambda n, send: send(.08 if n == 5 else 0))
    server.outputs = lambda n: np.zeros(2, np.float32)
    lan, frame, until = lan(server)
    left, at_start = [], []
    own_start = lan.own.start
    monkeypatch.setattr(lan.own, "start", lambda **given: (at_start.append(left[-1] if left else None), own_start(**given)))

    def unconfirmed():
      left.append(max(0, 393_000 - 100_000 * len(left)))
      return left[-1]
    monkeypatch.setattr(lan, "_unconfirmed", unconfirmed)
    for _ in range(4):
      left.clear()
      assert frame()[0] == "big"
    assert at_start == 4 * [0] and len(left) == 5  # 393, 293, 193, 93 and 0 kB
    until("own")
    left.clear()
    assert all(frame()[0] == "own" for _ in range(5)) and left == []  # it doesn't wait for that while it drives itself

    def broken():
      raise AttributeError("not on this system")
    until("big")
    for never in (lambda: 1 << 20, broken):  # a link that is stuck, and a system that can't tell
      monkeypatch.setattr(lan, "_unconfirmed", never)
      begin = time.monotonic()
      assert frame()[0] == "big" and time.monotonic() - begin < gpu_on_lan.SEND_S + .03
    assert lan.failed is None

  def test_unconfirmed_bytes(self):
    from openpilot.selfdrive.modeld.gpu_on_lan import Connection
    link = Connection("1.2.3.4")
    link._sock, server = self._tcp_pair()
    link._sock.setblocking(False)
    sent = link._sock.send(bytes(1 << 22))  # what fits, and the server doesn't read
    assert 0 < link._unconfirmed() <= sent
    server.setblocking(True)
    got = 0
    while got < sent:
      got += len(server.recv(1 << 20))
    time.sleep(.05)
    assert link._unconfirmed() == 0
    link._sock.close()
    server.close()

  @staticmethod
  def _tcp_pair():
    with socket.create_server(("127.0.0.1", 0)) as listener:
      client = socket.create_connection(listener.getsockname())
      return client, listener.accept()[0]

  def test_steps_are_logged_once_a_minute(self, lan, monkeypatch):
    from openpilot.selfdrive.modeld import gpu_on_lan
    said = []
    monkeypatch.setattr(gpu_on_lan, "LOG_FRAMES", 10)
    monkeypatch.setattr(gpu_on_lan.cloudlog, "info", said.append)
    _, frame, _ = lan(Server())
    for _ in range(25):
      frame()
    assert len(said) == 2 and "gpu on lan: ms to send a frame" in said[0]

  def test_on_device_model_does_not_wait_for_the_server(self, lan):
    server = Server(lambda n, send: send(.08 if n >= 5 and n % 3 == 0 else 0))
    lan, frame, until = lan(server)
    until("own")
    took = []
    for _ in range(100):
      begin = time.monotonic()
      assert frame()[0] == "own"
      took.append(time.monotonic() - begin)
    assert np.median(took) < .015 and np.percentile(took, 95) < .025 and len(server.frames) > 20  # .005 of it is the test's own

  def test_server_that_recovers_has_not_failed(self, lan, monkeypatch):
    from openpilot.selfdrive.modeld import gpu_on_lan
    monkeypatch.setattr(gpu_on_lan, "HISTORY_FRAMES", 15)
    slow = [True]
    server = Server(lambda n, send: send(.08 if slow[0] and n >= 5 and n % 3 == 0 else 0))
    server.outputs = lambda n: np.zeros(2, np.float32)
    lan, frame, until = lan(server)
    until("own")
    begin = time.monotonic()
    while time.monotonic() - begin < 1.85:  # close to the limit, and the history that is missing goes past it
      assert frame()[0] == "own"
    slow[0] = False
    while time.monotonic() - begin < 4. and frame()[0] == "own":
      time.sleep(.015)  # an answer is there by the next frame on a busy computer too
    assert lan.failed is None and lan.active == [] and 2. < time.monotonic() - begin < 4.

  def test_errors_are_failures_at_once(self, lan):
    start = lan
    for what in ("closed", "other frame", "no outputs", "not finite"):
      server = Server()
      if what == "closed":
        server.behave = lambda n, send, server=server: send(0) if n < 5 else server.conn.shutdown(socket.SHUT_RDWR)
      elif what == "other frame":
        server.answer_id = lambda i: i if int(i) < 5 else str(int(i) - 1)
      else:  # the server leaves them out if they aren't finite
        bad = [] if what == "no outputs" else [0., np.nan]
        server.outputs = lambda n, bad=bad: np.array([n, 1.] if n < 5 else bad, np.float32)
      lan, frame, _ = start(server)
      assert [frame()[0] for _ in range(7)] == 5 * ["big"] + 2 * ["own"] and lan.failed is not None, what

  def test_request_that_does_not_fit_the_connection_goes_on_with_the_next_frames(self, lan):
    server = Server()
    server.outputs = lambda n: np.zeros(2, np.float32)
    lan, frame, until = lan(server)
    assert frame()[0] == "big"
    server.reading.clear()  # the link takes a part of the frame and stops
    until("own")
    server.reading.set()
    until("big")
    assert lan.failed is None and [n for n, _ in server.frames] == list(range(len(server.frames)))

  def test_modeld_v2_waits_and_raises(self, lan, monkeypatch):
    from openpilot.selfdrive.modeld import gpu_on_lan
    monkeypatch.setattr(gpu_on_lan, "modeld_runs", lambda: False)
    server = Server(lambda n, send: send(.15, first=10) if n < 3 else time.sleep(1))
    lan = gpu_on_lan.GpuOnLan(server.target)
    assert lan.connect(1.) and lan.own is None
    inputs = np.zeros((2, 6, 4, 8), np.uint8), np.zeros((1, 8)), np.zeros((1, 2)), np.zeros((1, 2))
    assert [lan.infer(*inputs)[0] for _ in range(3)] == [0., 1., 2.] and lan.output_slices == {"action": slice(0, 2)}
    with self.assertRaises(TimeoutError):
      lan.infer(*inputs)
    server.sock.close()
    assert not gpu_on_lan.GpuOnLan(server.target).connect(0.)
