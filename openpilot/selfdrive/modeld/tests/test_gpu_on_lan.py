import http.server
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from openpilot.selfdrive.modeld.gpu_on_lan import parse_host, encode_infer_request, decode_infer_response, DEFAULT_PORT


def test_model_dispatch_preserves_local_copy_and_remote_slices():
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


def test_parse_host():
  assert parse_host("192.168.43.100") == ("192.168.43.100", DEFAULT_PORT)
  assert parse_host(" mac.local:9000 ") == ("mac.local", 9000)
  assert parse_host("[fe80::1]:8001") == ("fe80::1", 8001)
  assert parse_host("[fe80::1]") == ("fe80::1", DEFAULT_PORT)


def test_server_model():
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


def test_request_layout():
  tensors = {"img": np.arange(12, dtype=np.uint8).reshape(1, 3, 4), "action_t": np.array([[0.25, 0.5]], dtype=np.float32)}
  body, header_len = encode_infer_request(5, 42, True, tensors)
  header = json.loads(body[:header_len])
  assert header["id"] == "5"
  assert header["parameters"] == {"sequence_id": 42, "sequence_start": True, "sequence_end": False}
  assert [(i["name"], i["datatype"], i["shape"], i["parameters"]["binary_data_size"]) for i in header["inputs"]] == \
    [("img", "UINT8", [1, 3, 4], 12), ("action_t", "FP32", [1, 2], 8)]
  assert body[header_len:header_len + 12] == bytes(range(12))
  assert np.frombuffer(body[header_len + 12:], dtype=np.float32).tolist() == [0.25, 0.5]


def test_decode_response():
  outputs = np.array([1., 2., 3.], dtype=np.float32)
  header = json.dumps({"model_name": "driving_policy", "parameters": {"sequence_warm": True},
                       "outputs": [{"name": "outputs", "shape": [1, 3], "datatype": "FP32",
                                    "parameters": {"binary_data_size": 12}}]}).encode()
  parsed_header, parsed = decode_infer_response(header + outputs.tobytes(), len(header))
  assert parsed_header["parameters"]["sequence_warm"]
  np.testing.assert_array_equal(parsed, outputs)



def test_usb_target():
  from openpilot.selfdrive.modeld.gpu_on_lan import GpuOnLan
  for target, usb, host, port in (("", True, None, DEFAULT_PORT), ("usb", True, None, DEFAULT_PORT),
                                  ("USB:9000", True, None, 9000), ("10.0.0.2:8001", False, "10.0.0.2", 8001)):
    c = GpuOnLan(target)
    assert (c.usb, c.host, c.port) == (usb, host, port), target


def test_decoded_outputs_writable():
  outputs = np.ones(2, dtype=np.float32)
  header = json.dumps({"outputs": [{"name": "outputs", "parameters": {"binary_data_size": outputs.nbytes}}]}).encode()
  _, decoded = decode_infer_response(header + outputs.tobytes(), len(header))
  decoded -= 1  # the parser's softmax does this
