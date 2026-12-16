"""Comma four style model confidence indicator for the 3X driving screen."""
import math
import time
import numpy as np

import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.sunnypilot.onroad.augmented_road_view import BORDER_COLORS_SP
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.lib.polygon import Gradient, draw_polygon

CONFIDENCE_PANEL_WIDTH = 120
MODEL_MAX_AGE = 0.5
_CIRCLE_POINTS = tuple((math.cos(i * math.tau / 48), math.sin(i * math.tau / 48)) for i in range(49))


def draw_circle_gradient(center_x: float, center_y: float, radius: int, top: rl.Color, bottom: rl.Color) -> None:
  """Draw only the circle, preserving the translucent background around it."""
  screen = rl.Rectangle(0, 0, gui_app.width, gui_app.height)
  gradient = Gradient(start=(0, 1 - (center_y - radius) / gui_app.height), end=(0, 1 - (center_y + radius) / gui_app.height),
                      colors=[bottom, top], stops=[0.0, 1.0])
  draw_polygon(screen, np.asarray(_CIRCLE_POINTS, dtype=np.float32) * radius + (center_x, center_y), gradient=gradient)


def model_confidence(status: UIStatus, brake_probs, steer_probs) -> float | None:
  """Use the active axes' intervention predictions, not a probability of safe driving."""
  arrays = (steer_probs,) if status == UIStatus.LAT_ONLY else (brake_probs,) if status == UIStatus.LONG_ONLY else (brake_probs, steer_probs)
  confidence = 1.0
  for probs in arrays:
    if not len(probs) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probs):
      return None
    confidence *= 1.0 - max(probs)
  return confidence


def confidence_colors(value: float, status: UIStatus) -> tuple[rl.Color, rl.Color]:
  if status == UIStatus.DISENGAGED:
    return rl.Color(102, 102, 102, 255), rl.Color(26, 26, 26, 255)
  if status in (UIStatus.LAT_ONLY, UIStatus.LONG_ONLY):
    color = BORDER_COLORS_SP[status]
    return color, color
  if status == UIStatus.OVERRIDE:
    return rl.Color(255, 255, 255, 255), rl.Color(82, 82, 82, 255)
  if value > 0.5:
    return rl.Color(0, 255, 204, 255), rl.Color(0, 255, 38, 255)
  if value > 0.2:
    return rl.Color(255, 200, 0, 255), rl.Color(255, 115, 0, 255)
  return rl.Color(255, 0, 21, 255), rl.Color(255, 0, 89, 255)


class ModelConfidenceRenderer(Widget):
  def __init__(self):
    super().__init__()
    self._confidence_filter = FirstOrderFilter(0.0, 0.5, 1 / gui_app.target_fps)
    self._has_value = False
    self._started_time = None
    self.set_enabled(False)  # Display only; touches still belong to the road view.

  def _reset(self):
    self._has_value = False
    self._confidence_filter.x = 0.0

  def _update_state(self):
    sm = ui_state.sm
    if self._started_time != ui_state.started_time:
      self._reset()
      self._started_time = ui_state.started_time

    # A frozen or malformed prediction must never leave a high confidence dot onscreen.
    if not ui_state.model_confidence or not ui_state.started:
      self._reset()
      return
    now = time.monotonic()
    # UIStateSP.update_status uses MADS even for ENGAGED, OVERRIDE and DISENGAGED.
    # Neither state source may be stale when selecting a color or animation.
    for service in ('selfdriveState', 'selfdriveStateSP'):
      if (not sm.valid[service] or not sm.alive[service] or not ui_state.received_since_started(service) or
          not 0 <= now - sm.recv_time[service] <= MODEL_MAX_AGE):
        self._reset()
        return
    if ui_state.status == UIStatus.DISENGAGED:
      # Like the four, rest at the bottom independently of model confidence.
      self._confidence_filter.update(0.0)
      self._has_value = True
      return
    service = 'modelV2'
    if (not sm.valid[service] or not sm.alive[service] or not ui_state.received_since_started(service) or
        not 0 <= now - sm.recv_time[service] <= MODEL_MAX_AGE):
      self._reset()
      return
    predictions = sm['modelV2'].meta.disengagePredictions
    value = model_confidence(ui_state.status, predictions.brakeDisengageProbs, predictions.steerOverrideProbs)
    if value is None:
      self._reset()
      return
    self._confidence_filter.update(value)
    self._has_value = True

  def _render(self, rect: rl.Rectangle):
    if not ui_state.model_confidence or not ui_state.started or rect.width <= 0 or rect.height <= 0:
      return

    if not ui_state.driving_layout:
      rl.draw_rectangle_rec(rect, rl.Color(0, 0, 0, 100))
    radius = min(40, math.floor(min(rect.width, rect.height) / (2 * math.sqrt(2))) - 1)
    if radius < 1:
      return
    # Missing data uses a neutral marker at the bottom, never an old high value.
    value = min(1.0, max(0.0, self._confidence_filter.x)) if self._has_value else 0.0
    padding = math.ceil(radius * math.sqrt(2)) + 1
    x = int(rect.x + rect.width / 2)
    y = int(rect.y + padding + (1 - value) * (rect.height - 2 * padding))
    top, bottom = confidence_colors(value, ui_state.status if self._has_value else UIStatus.DISENGAGED)
    if ui_state.driving_layout:
      rl.draw_circle(x, y + 2, radius + 3, rl.Color(0, 0, 0, 110))
    draw_circle_gradient(x, y, radius, top, bottom)
