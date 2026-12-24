"""The models page shows the big model the lan gpu server runs."""
import threading
import time
from types import SimpleNamespace

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.sunnypilot import model_info
from openpilot.selfdrive.ui.sunnypilot.ui_state import LanGpuState


def state(monkeypatch):
  ui_state = SimpleNamespace(lan_gpu_state=LanGpuState.READY, lan_gpu_model=None, params={"GpuOnLanHost": "10.0.0.2:8001"})
  monkeypatch.setattr(model_info, "ui_state", ui_state)
  monkeypatch.setattr(model_info, "lan_gpu_server", model_info.LanGpuServer())
  return ui_state


class TestLanGpuModel(OpenpilotTestCase):
  def test_onroad_states(self, state):
    for lan_state, model, shown in ((LanGpuState.DISABLED, None, None), (LanGpuState.ACTIVE, "Springbock Model", ("Springbock Model", "driving")),
                                    (LanGpuState.FALLBACK, "Springbock Model", ("Springbock Model", "failed")),
                                    (LanGpuState.CONNECTING, None, ("big model", "loading"))):
      state.lan_gpu_state, state.lan_gpu_model = lan_state, model
      assert model_info.lan_gpu_slot() == shown

  def test_asks_the_server_between_drives(self, state, monkeypatch):
    answer, asked, done = ["Springbock Model"], [], threading.Event()

    def server_model(target):
      asked.append(target)
      done.wait(5)  # a slow server doesn't hold up the page
      return answer[0]

    clock = [100.0]
    monkeypatch.setattr(model_info, "server_model", server_model)
    monkeypatch.setattr(model_info.time, "monotonic", lambda: clock[0])

    def answered():
      done.set()
      while model_info.lan_gpu_server._asking:
        time.sleep(.001)
      done.clear()
      return model_info.lan_gpu_slot()

    assert model_info.lan_gpu_slot()[1] == "asking"
    assert answered() == ("Springbock Model", "ready")
    assert asked == ["10.0.0.2:8001"]  # once, however often the page is drawn

    answer[0] = None
    clock[0] += model_info.LanGpuServer.ASK_EVERY
    assert model_info.lan_gpu_slot() == ("Springbock Model", "ready")  # until the next answer
    assert answered()[1] == "missing"

    answer[0] = "Impala Model v1.2"
    clock[0] += 60  # the page was closed
    assert model_info.lan_gpu_slot()[1] == "asking"
    assert answered() == ("Impala Model v1.2", "ready")
