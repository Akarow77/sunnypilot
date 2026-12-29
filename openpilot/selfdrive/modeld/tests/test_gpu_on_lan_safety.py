"""Faults at the boundary between a LAN model and modeld's warm standby."""
import json
from unittest.mock import Mock, patch

import numpy as np

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld import gpu_on_lan as lan
from openpilot.selfdrive.modeld.tests.test_gpu_on_lan_drives import Drive


class TestSafety(OpenpilotTestCase):
  def test_hard_timeout_also_applies_to_an_answer_available_at_the_next_poll(self):
    # Previous poll just missed a reply. By the next one it has exceeded the
    # hard timeout, even though the socket is now readable.
    d = Drive(self, lambda n: (.276 if n == 1 else .01, ""), TIMEOUT_S=.275)
    assert d.frame().who == "big"
    for _ in range(20):
      assert d.frame().who == "own"
    assert isinstance(d.lan.failed, TimeoutError)
    assert d.active == [("GpuOnLanActive", False)]
    assert len(d.link.got) == 2

  def test_answer_finishing_past_its_deadline_cannot_drive(self):
    d = Drive(self, lambda n: (.099 if n == 1 else .02, ""))
    assert d.frame().who == "big"
    outputs = d.lan.outputs

    def busy(deadline):
      out = outputs(deadline)
      d.clock.sleep(.004)
      return out

    d.lan.outputs = busy
    f = d.frame()
    assert f.who == "own" and f.frame == d.camera and not f.failed
    assert d.lan._asked_at is None
    d.lan.outputs = outputs
    assert d.frame().who == "own"
    assert d.link.got == d.calls

  def test_return_requires_a_timely_answer_including_decoding(self):
    d = Drive(self, lambda n: (.039, ""))
    d.lan.driving = False
    d.lan._fit_at = d.clock.now
    d.lan._in_time = lan.HISTORY_FRAMES + lan.KEEP_UP_FRAMES - 1
    outputs = d.lan.outputs

    def busy(deadline):
      out = outputs(deadline)
      d.clock.sleep(.002)
      return out

    d.lan.outputs = busy
    f = d.frame()
    assert f.who == "own" and not f.failed and d.lan._in_time < lan.HISTORY_FRAMES

  def test_stock_model_will_not_start_without_its_standby(self):
    c = lan.GpuOnLan("127.0.0.1")
    sock = Mock()
    with patch.object(c, "_connect", return_value=sock), patch.object(lan, "modeld_runs", return_value=True), \
         patch.object(lan, "OnDeviceModel", side_effect=RuntimeError("load failed")), patch.object(lan, "cloudlog"):
      assert not c.connect(0.)
      assert c._sock is None
      sock.close.assert_called_once()

  def test_failed_session_is_terminal_even_if_the_socket_could_reconnect(self):
    d = Drive(self, lambda n: (.01, "reset" if n == 1 else ""))
    d.link.close = Mock(side_effect=OSError("already disconnected"))
    assert d.frame().who == "big"
    assert d.frame().who == "own"
    cause = d.lan.failed
    assert isinstance(cause, ConnectionResetError)
    d.lan._fail(TimeoutError("another failure"))
    d.lan._connect = Mock()
    assert not d.lan.connect(0)
    d.lan._connect.assert_not_called()
    assert d.lan.failed is cause and d.active == [("GpuOnLanActive", False)]
    d.link.close.assert_called_once()
    assert d.lan._sock is None and d.lan._asked_at is None
    assert not d.lan._to_send and not d.lan._received
    for _ in range(400):
      f = d.frame()
      assert f.who == "own" and f.frame == d.camera
    assert len(d.link.got) == 2

  def test_server_fault_or_corrupt_tensor_cannot_drive_even_if_numbers_look_finite(self):
    for fault in ("non_finite", "datatype", "shape", "unaligned", "trailing", "duplicate", "zero_history", "bool_history"):
      with self.subTest(fault):
        d = Drive(self, lambda n: (.01, ""))
        read = d.lan._read_response
        assert d.frame().who == "big"

        def faulty(deadline, fault=fault, read=read):
          status, headers, body = read(deadline)
          key = "inference-header-content-length"
          length = int(headers[key])
          head, data = json.loads(body[:length]), body[length:]
          out = head["outputs"][0]
          if fault == "non_finite":
            head["parameters"]["non_finite"] = True
          elif fault == "datatype":
            out["datatype"] = "INT32"
          elif fault == "shape":
            out["shape"] = [1, 2]
          elif fault == "unaligned":
            out["parameters"]["binary_data_size"] = len(data) + 1
            data += b"\x00"
          elif fault == "trailing":
            data += b"\x00" * 4
          elif fault == "duplicate":
            head["outputs"].append(out)
          else:
            head["parameters"]["history_frames"] = True if fault == "bool_history" else 0
          encoded = json.dumps(head).encode()
          return status, {**headers, key: str(len(encoded))}, encoded + data

        d.lan._read_response = faulty
        f = d.frame()
        assert f.failed and f.who == "own" and f.frame == d.camera
        assert d.active == [("GpuOnLanActive", False)]

  def test_one_action_value_is_not_a_steering_and_acceleration_pair(self):
    d = Drive(self, lambda n: (.01, ""))
    d.lan.server_slices = {**d.lan.server_slices, "action": slice(2, 4)}
    f = d.frame()
    assert f.failed and f.who == "own" and f.frame == d.camera

  def test_invalid_response_lengths_do_not_wait_for_a_body(self):
    for raw in (b"HTTP/1.1 200 OK\r\nContent-Length: 99999999\r\n\r\n",
                b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nab",
                b"x" * (lan.MAX_REPLY_BYTES + 1)):
      c = lan.Connection("127.0.0.1")
      c._sock = Mock()
      c._received.extend(raw)
      with self.assertRaises(ConnectionError):
        c._read_response(0)
      c._sock.recv.assert_not_called()

  def test_no_server_with_an_unavailable_model(self):
    conn = Mock()
    desc = Mock(status=503)
    desc.read.return_value = b'{"parameters":{"output_slices":"{}"}}'
    conn.getresponse.side_effect = [Mock(status=200), desc]
    with patch.object(lan.http.client, "HTTPConnection", return_value=conn), patch.object(lan, "cloudlog"):
      c = lan.Connection("127.0.0.1")
      assert not c.connect(0.)
      conn.close.assert_called_once()
      assert c._sock is None

  def test_zero_byte_write_does_not_spin_or_try_the_same_frame_again(self):
    d = Drive(self, lambda n: (.01, ""))
    d.link.send = Mock(side_effect=[0, AssertionError("retried a closed socket")])
    f = d.frame()
    assert f.failed and f.who == "own" and isinstance(d.lan.failed, ConnectionError)
    d.link.send.assert_called_once()

  def test_invalid_standby_result_does_not_advance_state(self):
    from tinygrad import Tensor

    model = lan.OnDeviceModel.__new__(lan.OnDeviceModel)
    model._running = True
    # finish() receives the downloaded tensor on the host. This check does
    # not need to compile a graph or initialize a second GPU context.
    current = Tensor(np.zeros((1, 2), np.float32), device="NPY")
    poisoned = Tensor(np.array([[0., np.nan]], np.float32), device="NPY")
    model._states = {"state": "next_state"}
    model._inputs, model._outputs = {"state": current}, {"next_state": poisoned}
    model._download = lambda: poisoned
    with self.assertRaisesRegex(RuntimeError, "not finite"):
      model.finish()
    assert model._inputs["state"] is current
