"""The native V2 runner and the stock LAN selector share one camera frame, not a prediction cache."""
import json
import unittest
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock, patch

import numpy as np

from openpilot.selfdrive.modeld import gpu_on_lan as lan
from openpilot.selfdrive.modeld.tests.test_gpu_on_lan_drives import Clock, Link, reply

if TYPE_CHECKING:
  from openpilot.sunnypilot.modeld_v2.model_adapters import NativeTinygradAdapter

LAYOUT = {"lane_lines": (0, 528), "lane_lines_prob": (528, 536), "road_edges": (536, 800), "meta": (800, 855),
          "desire_pred": (855, 887), "pose": (887, 899), "wide_from_device_euler": (899, 905), "road_transform": (905, 917),
          "plan": (917, 1907), "lead": (1907, 2051), "lead_prob": (2051, 2054), "desire_state": (2054, 2062),
          "action": (2062, 2066), "pad": (2066, 2068)}
SHAPES = {"new_img": [2, 6, 128, 256], "desire": [8], "traffic_convention": [1, 2], "action_t": [1, 2]}


def metadata():
  return {"parameters": {"model_name": "Test", "output_slices": json.dumps(LAYOUT), "clear_turn_desire": True},
          "inputs": [{"name": k, "shape": v.copy(), "datatype": "UINT8" if k == "new_img" else "FP32"} for k, v in SHAPES.items()],
          "outputs": [{"name": "outputs", "shape": [1, 2068], "datatype": "FP32"}]}


class Adapter:
  is_native = True
  chestnut = False
  # Deliberately different order/offset from the LAN metadata.
  vision_output_slices = {k: slice(lo+4, hi+4) for k, (lo, hi) in LAYOUT.items()}
  input_specs = {"new_img": ((2, 6, 128, 256), "|u1", "CPU")}

  def __init__(self):
    self.camera = 0
    self.numpy_inputs = {}
    self.state_pairs = {"history": "next_history"}
    self.input_queues: dict[str, np.ndarray] = {"history": np.zeros(1, np.int64)}
    self.outputs: dict[str, np.ndarray] = {"outputs": np.zeros((1, 2580), np.float32), "next_history": np.zeros(1, np.int64)}
    self.runs, self.warps = [], []
    self.lat, self.long = 0., 0.
    self.frame = np.zeros(SHAPES["new_img"], np.uint8)

  def warp(self):
    self.warps.append(self.camera)
    self.frame.flat[0] = self.camera % 256
    return SimpleNamespace(numpy=lambda: self.frame)

  def run(self, remote=None):
    if remote is not None:
      return remote()
    self.runs.append(self.camera)
    self.outputs["next_history"][0] = self.input_queues["history"][0] + 1
    self.outputs["next_history"], self.input_queues["history"] = self.input_queues["history"], self.outputs["next_history"]
    raw = self.outputs["outputs"]
    raw[0, 4] = self.camera
    raw[0, 2066:2068] = [self.lat, self.long]
    return SimpleNamespace(numpy=lambda: raw)


class Wire(Link):
  def __init__(self, drive):
    super().__init__(drive)
    self.requests = []

  def setsockopt(self, *_):
    pass

  def send(self, data):
    head, body = bytes(data).split(b"\r\n\r\n", 1)
    headers = dict(line.lower().split(": ", 1) for line in head.decode().split("\r\n")[1:])
    n = int(headers["inference-header-content-length"])
    packet = json.loads(body[:n])
    assert int(headers["content-length"]) == len(body) == n + 393216 + 48
    assert body[n] == self.drive.local.camera % 256
    self.requests.append(packet)
    a = np.zeros(2068, np.float32)
    a[0], a[2062], a[2063] = self.drive.local.camera, self.drive.lat, self.drive.long
    ident = packet["id"] if not self.drive.corrupt else "-1"
    self.arriving.append((self.clock.now + self.drive.delay, reply(ident, a, history=len(self.requests))))
    return len(data)


class TestV2Standby(unittest.TestCase):
  def setUp(self):
    self.local, self.info = Adapter(), metadata()
    self.adapter = cast("NativeTinygradAdapter", self.local)
    self.clock, self.params = Clock(), Mock()
    self.wire = Wire(self)
    self.http = Mock(sock=self.wire)
    self.delay, self.lat, self.long, self.corrupt = .012, 0., 0., False
    for p in (patch.object(lan, "Params", return_value=self.params), patch.object(lan, "time", self.clock),
              patch.object(lan, "cloudlog"), patch.object(lan.http.client, "HTTPConnection", return_value=self.http),
              patch.object(lan, "modeld_runs", side_effect=AssertionError("runner is explicit")),
              patch.object(lan, "OnDeviceModel", side_effect=AssertionError("never load a second graph"))):
      p.start()
      self.addCleanup(p.stop)

  def connect(self, ok=True):
    self.http.getresponse.side_effect = [Mock(status=200), Mock(status=200, read=lambda: json.dumps(self.info).encode())]
    self.g = lan.GpuOnLan("127.0.0.1")
    self.g._unconfirmed = lambda: 0
    self.g._wait_until_under_way = lambda deadline: None
    assert self.g.connect(0., v2_adapter=self.adapter) is ok
    if not ok:
      assert self.g._sock is None and self.g.own is None

  def frame(self, clear=False, pulse=0, turning=False):
    self.clock.now += .05
    self.local.camera += 1
    d = np.zeros(8, np.float32)
    if pulse:
      d[pulse] = 1.
    before = self.clock.now
    data, sl = self.g.infer_v2(d, np.array([1., 0.]), np.array([.3, .8]), clear_turn=clear, turning=turning)
    assert self.clock.now - before <= lan.LATE_S + 1e-8
    assert sl is (self.g.server_slices if self.g.driving else self.local.vision_output_slices)
    assert data[sl["lane_lines"].start] == self.local.camera
    assert self.local.runs == list(range(1, self.local.camera + 1))
    assert self.local.input_queues["history"][0] == self.local.camera
    return data[sl["action"]][:2]

  def test_fast_server_advances_local_history_exactly_once(self):
    self.connect()
    self.lat, self.long = .2, -.4
    for _ in range(12):
      np.testing.assert_allclose(self.frame(), [.2, -.4])
    assert self.g.driving and self.g.failed is None
    assert len(self.wire.requests) == len(self.local.runs)
    assert self.wire.requests[0]["parameters"]["sequence_start"]
    assert all(not p["parameters"]["sequence_start"] for p in self.wire.requests[1:])
    self.params.put_bool.assert_not_called()

  def test_late_frame_uses_current_local_output_and_fades_only_lateral(self):
    self.connect()
    self.lat, self.long = .2, -.1
    self.local.lat, self.local.long = -.2, .3
    self.frame()
    self.delay = .14
    np.testing.assert_allclose(self.frame(), [.2, .3])
    assert not self.g.driving and self.g.failed is None
    self.delay = .01
    result = self.frame()
    assert -.2 < result[0] < .2 and np.isclose(result[1], .3)
    assert np.isclose(self.local.outputs["outputs"][0, 2066], -.2)
    self.params.put_bool.assert_not_called()

  def test_return_waits_for_agreement_and_settled_desire(self):
    self.connect()
    self.delay = .11
    self.frame()
    self.delay = .01
    self.lat = .6
    for _ in range(lan.HISTORY_FRAMES + lan.KEEP_UP_FRAMES + 5):
      self.frame()
      assert not self.g.driving
    self.lat = .01
    self.frame(pulse=3)
    for _ in range(lan.SETTLED_FRAMES-1):
      self.frame()
      assert not self.g.driving
    self.frame()
    assert self.g.driving and self.g.failed is None

  def test_expired_or_wrong_frame_cannot_reenter(self):
    self.connect()
    self.frame()
    self.corrupt = True
    self.local.long = -.5
    assert self.frame()[1] == -.5
    assert self.g.failed is not None and not self.g.driving
    self.corrupt = False
    for _ in range(5):
      self.frame()
    assert self.local.warps == [1, 2] and len(self.wire.requests) == 2
    self.params.put_bool.assert_called_once_with("GpuOnLanActive", False)
    assert not self.g.connect(0., v2_adapter=self.adapter)

  def test_silent_peer_never_blocks_for_three_seconds(self):
    self.connect()
    self.delay = 8.
    for _ in range(65):
      self.frame()
      assert not self.g.driving
    assert isinstance(self.g.failed, TimeoutError)
    assert len(self.wire.requests) == 1
    self.params.put_bool.assert_called_once_with("GpuOnLanActive", False)

  def test_invalid_remote_result_falls_back_permanently(self):
    self.connect()
    self.lat = np.nan
    self.local.long = .5
    assert self.frame()[1] == .5
    assert self.g.failed is not None and not self.g.driving
    self.params.put_bool.assert_called_once_with("GpuOnLanActive", False)

  def test_warp_failure_keeps_the_fused_local_graph(self):
    self.connect()
    self.frame()
    self.local.warp = Mock(side_effect=RuntimeError("unavailable"))
    self.frame()
    self.frame()
    assert self.g.failed is not None and not self.g.driving
    self.local.warp.assert_called_once()
    self.params.put_bool.assert_called_once_with("GpuOnLanActive", False)

  def test_local_bad_tensor_restores_previous_queue_and_is_not_reused(self):
    standby = lan.NativeV2Standby(self.adapter)
    self.local.camera = 1
    standby.start()
    current = self.local.input_queues["history"]
    self.local.lat = np.nan
    with self.assertRaisesRegex(RuntimeError, "invalid V2 standby"):
      standby.start()
    assert self.local.input_queues["history"] is current and current[0] == 1
    with self.assertRaises(RuntimeError):
      standby.finish()

  def test_turn_clear_sent_once_and_only_when_supported(self):
    self.connect()
    self.frame(pulse=1)
    self.frame(clear=True)
    self.frame()
    assert [p["parameters"].get("clear_turn_desire") for p in self.wire.requests] == [None, True, None]

  def test_old_mac_gets_unchanged_requests(self):
    self.info["parameters"].pop("clear_turn_desire")
    self.connect()
    self.frame(pulse=1)
    self.frame(clear=True)
    assert all("clear_turn_desire" not in p["parameters"] for p in self.wire.requests)

  def test_defer_clear_until_next_request(self):
    self.connect()
    self.delay = .19
    self.frame(pulse=2)
    self.delay = .01
    self.frame(clear=True)
    assert len(self.wire.requests) == 1
    self.frame()
    assert self.wire.requests[-1]["parameters"]["clear_turn_desire"] is True
    self.frame()
    assert "clear_turn_desire" not in self.wire.requests[-1]["parameters"]

  def test_new_turn_cancels_deferred_clear(self):
    self.connect()
    self.delay = .19
    self.frame()
    self.frame(clear=True)
    self.frame(turning=True)
    assert len(self.wire.requests) == 2
    assert "clear_turn_desire" not in self.wire.requests[-1]["parameters"]

  def test_incompatible_local_never_contacts_server(self):
    self.local.is_native = False
    self.connect(False)
    self.http.request.assert_not_called()

  def test_malformed_server_layout_is_rejected_before_any_camera_data(self):
    for rows in ({**LAYOUT, "plan": [0, 990]}, {**LAYOUT, "action": [2062, 2063]},
                 {**LAYOUT, "action": [2062, 9000]}, {k: v for k, v in LAYOUT.items() if k != "lane_lines"}):
      self.info["parameters"]["output_slices"] = json.dumps(rows)
      self.connect(False)
      assert not self.wire.requests

  def test_unknown_image_format_never_sends_frames(self):
    self.info["inputs"][0]["datatype"] = "FP32"
    self.connect(False)
    assert not self.wire.requests
