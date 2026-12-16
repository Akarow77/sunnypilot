"""Compact comma four indicators over the full 3X road view."""
import math
import time
from dataclasses import dataclass

import numpy as np
import raylib_nb as rl
from opendbc.car.structs import car

from openpilot.selfdrive.ui.mici.onroad import DIMMED_ICON_ALPHA, glow_highlight_texture
from openpilot.selfdrive.ui.mici.onroad.driver_state import CONE_COLOR_GREEN, PERSON_ORANGE
from openpilot.selfdrive.ui.mici.onroad.long_indicator import LongIndicator
from openpilot.selfdrive.ui.mici.onroad.model_renderer import ModelRenderer as FourModelRenderer, StopPoint
from openpilot.selfdrive.ui.mici.onroad.status import StatusFade
from openpilot.selfdrive.ui.onroad.alert_renderer import AlertSize, AlertStatus, get_alert
from openpilot.selfdrive.ui.onroad.model_renderer import LeadVehicle, ModelRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.augmented_road_view import BORDER_COLORS_SP
from openpilot.selfdrive.ui.sunnypilot.onroad.blendful import BlendfulRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.confidence import CONFIDENCE_PANEL_WIDTH
from openpilot.selfdrive.ui.sunnypilot.onroad.developer_ui import DeveloperUiState
from openpilot.selfdrive.ui.sunnypilot.onroad.driver_state import DriverStateRendererSP
from openpilot.selfdrive.ui.sunnypilot.onroad.rocket_fuel import RocketFuel
from openpilot.selfdrive.ui.sunnypilot.ui_state import DrivingIconSize, DrivingLayout
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.lib.polygon import draw_polygon

WHEEL_COLORS = {UIStatus.ENGAGED: rl.Color(*CONE_COLOR_GREEN, 255), UIStatus.OVERRIDE: rl.WHITE, UIStatus.DISENGAGED: rl.WHITE,
                UIStatus.LAT_ONLY: BORDER_COLORS_SP[UIStatus.LAT_ONLY], UIStatus.LONG_ONLY: rl.WHITE}
MAX_AGE = 0.5


@dataclass(frozen=True)
class IndicatorSize:
  wheel: int
  driver: int
  width: int
  height: int
  long_scale: float


COMPACT_SIZES = {
  DrivingIconSize.SMALL: IndicatorSize(92, 112, 366, 126, 1.20),
  DrivingIconSize.MEDIUM: IndicatorSize(112, 132, 426, 150, 1.44),
  DrivingIconSize.LARGE: IndicatorSize(128, 152, 486, 170, 1.64),
}

SPLIT_SIZES = {
  DrivingIconSize.SMALL: IndicatorSize(120, 0, 300, 150, 1.26),
  DrivingIconSize.MEDIUM: IndicatorSize(140, 0, 336, 170, 1.48),
  DrivingIconSize.LARGE: IndicatorSize(156, 0, 374, 186, 1.66),
}


def split_centers(road: rl.Rectangle, size: IndicatorSize) -> tuple[float, float, float]:
  # The wheel is centered above REL DIST even if the sidebar or confidence gauge is toggled.
  wheel_x = road.x + road.width - (CONFIDENCE_PANEL_WIDTH if ui_state.model_confidence else 0) - 132
  return wheel_x - size.width / 2, wheel_x, road.y + 154


def fresh(service: str, now: float) -> bool:
  sm = ui_state.sm
  return (sm.valid[service] and sm.alive[service] and ui_state.received_since_started(service)
          and 0 <= now - sm.recv_time[service] <= MAX_AGE)


def lateral_active(now: float) -> bool:
  """MADS can be enabled before the car is ready or while steering is paused."""
  sm = ui_state.sm
  if not fresh("carControl", now) or not fresh("pandaStates", now) or not sm["carControl"].latActive:
    return False
  if sm["carState"].steerFaultTemporary or sm["carState"].steerFaultPermanent:
    return False

  safety = car.CarParams.SafetyModel
  pandas = [ps for ps in sm["pandaStates"] if ps.safetyModel not in (safety.silent, safety.noOutput)]
  mads = sm["selfdriveStateSP"].mads.available
  return bool(pandas) and all(ps.safetyModel != safety.elm327 and (ps.controlsAllowedLateral if mads else ps.controlsAllowed)
                              for ps in pandas)


def status_rect(road: rl.Rectangle, size: IndicatorSize, top: bool, rhd: bool) -> rl.Rectangle:
  width = size.width
  right = road.x + road.width - (CONFIDENCE_PANEL_WIDTH if ui_state.model_confidence else 0)
  if top:
    # Above the right-side debug column (y+260), below the road name (y+56).
    x, y = right - width - 32, road.y + 60
  else:
    bottom_bar = ui_state.developer_ui in (DeveloperUiState.BOTTOM, DeveloperUiState.BOTH)
    right_column = ui_state.developer_ui in (DeveloperUiState.RIGHT, DeveloperUiState.BOTH)
    y = road.y + road.height - size.height - 32 - (61 if bottom_bar else 0)
    x = road.x + (RocketFuel.BAR_WIDTH + 16 if ui_state.rocket_fuel else 32)
    # The right-hand position can intersect the arc with the sidebar or telemetry open.
    if rhd and not ui_state.torque_bar:
      x = right - width - 32 - (230 if right_column else 0)
    if ui_state.torque_bar:
      # Keep the chosen icon size. Only tighten spacing if the sidebar narrows the road.
      width = min(width, road.x + road.width / 2 - 445 - x)
  return rl.Rectangle(x, y, width, size.height)


class RoadModel(FourModelRenderer):
  """Keep 3X path width, chevrons, lead data and disengaged view, with four's lane and stop cues."""
  LANE_LINE_WIDTHS = (0.025, 0.095, 0.095, 0.025)
  ROAD_EDGE_WIDTH = 0.045

  def __init__(self):
    super().__init__()
    # 3X's projection already includes the viewport origin.
    self.blendful = BlendfulRenderer()
    self._started_time = None
    self._active = False

  def _draw_offset(self) -> np.ndarray:
    return ModelRenderer._draw_offset(self)

  def _render(self, rect: rl.Rectangle):
    sm = ui_state.sm
    now = time.monotonic()
    if self._started_time != ui_state.started_time:
      self._started_time = ui_state.started_time
      self._stop_point = StopPoint()
      self._torque_filter.x = 0.0
      self._status = StatusFade(0.1)
    if not fresh("modelV2", now):
      return
    model = sm["modelV2"]
    if (len(model.laneLines) != 4 or len(model.roadEdges) != 2 or len(model.laneLineProbs) != 4 or len(model.roadEdgeStds) != 2
        or not len(model.position.x) or any(len(p.x) != len(p.y) or len(p.x) != len(p.z)
                                            for p in (model.position, *model.laneLines, *model.roadEdges))):
      return
    self._visible = 1.0
    torque = -sm["carOutput"].actuatorsOutput.torque
    self._torque_filter.update(torque if math.isfinite(torque) and fresh("carOutput", now) else 0.0)
    self._active = (ui_state.status != UIStatus.DISENGAGED and fresh("selfdriveState", now)
                    and fresh("selfdriveStateSP", now) and fresh("carState", now))
    ModelRenderer._render(self, rect)

  def _draw_lane_lines(self):
    if not self._active:
      ModelRenderer._draw_lane_lines(self)
      return
    for i, line in enumerate(self._lane_lines):
      if line.projected_points.size:
        color = self._get_ll_color(float(self._lane_line_probs[i]), i in (1, 2), i < 2)
        draw_polygon(self._rect, line.projected_points, color)
    # Keep the distinct red 3X road boundaries, even with green adjacent lanes.
    for i, edge in enumerate(self._road_edges):
      if edge.projected_points.size:
        alpha = np.clip(1.0 - self._road_edge_stds[i], 0.0, 1.0)
        draw_polygon(self._rect, edge.projected_points, rl.Color(255, 0, 0, int(alpha * 255)))

  def _draw_path(self):
    ModelRenderer._draw_path(self)

  def _draw_lead_indicator(self):
    sm = ui_state.sm
    if not fresh("radarState", time.monotonic()):
      self._lead_vehicles = [LeadVehicle(), LeadVehicle()]
      return
    if self._active and fresh("longitudinalPlan", time.monotonic()) and all(len(lead.x) and len(lead.y) for lead in sm["modelV2"].leadsV3):
      self._update_lead_bars(sm)
      stop = self._stop_point
      if stop.bar.size and stop.fade_filter.x > 0.01 and np.isfinite(stop.bar).all():
        draw_polygon(self._rect, stop.bar, rl.Color(255, 255, 255, round(255 * stop.fade_filter.x)))
    ModelRenderer._draw_lead_indicator(self)


class CompactLongIndicator(LongIndicator):
  """Use the original lead detection, personality animation and stock cruise dial at 3X size."""
  def __init__(self, scale: float):
    self._icon_scale = scale
    super().__init__()

  def _texture(self, name: str, width: int, height: int) -> rl.Texture:
    return LongIndicator._texture(name, round(width * self._icon_scale), round(height * self._icon_scale))

  def _draw_centered(self, texture: rl.Texture, rect: rl.Rectangle, y: float, alpha: float) -> None:
    cx, cy = rect.x + rect.width / 2, rect.y + rect.height / 2
    pos = rl.Vector2(cx - texture.width / 2, cy + (y - 120) * self._icon_scale - texture.height / 2)
    if alpha < 0.01:
      return
    tint = rl.Color(220, 135, 255, round(alpha * 255)) if ui_state.status == UIStatus.LONG_ONLY else rl.Color(255, 255, 255, round(alpha * 255))
    rl.draw_texture_ex(texture, rl.Vector2(pos.x, pos.y + 2), 0.0, 1.0, rl.Color(0, 0, 0, round(alpha * 120)))
    rl.draw_texture_ex(texture, pos, 0.0, 1.0, tint)


class FourStatus:
  def __init__(self, layout: DrivingLayout, icon_size: DrivingIconSize):
    self.size = (SPLIT_SIZES if layout == DrivingLayout.SPLIT else COMPACT_SIZES)[icon_size]
    self.driver = DriverStateRendererSP(in_panel=True) if layout == DrivingLayout.COMPACT else None
    self.long = CompactLongIndicator(self.size.long_scale)
    self.long.set_should_draw(True)
    self.long.set_enabled(False)
    self.wheel = gui_app.texture("icons_mici/wheel.png", self.size.wheel, self.size.wheel)
    self.highlight = glow_highlight_texture("icons_mici/wheel.png", self.size.wheel)
    self._status = StatusFade(0.1)
    self._started_time = None

  def render(self, road: rl.Rectangle):
    alert = get_alert(ui_state.sm)
    if alert and alert.size == AlertSize.full:
      return

    now = time.monotonic()
    if self._started_time != ui_state.started_time:
      self._started_time = ui_state.started_time
      self._status = StatusFade(0.1)
    live = all(fresh(k, now) for k in ("selfdriveState", "selfdriveStateSP", "carState"))
    warning = bool(alert and (alert.status != AlertStatus.normal or alert.visual_alert == car.CarControl.HUDControl.VisualAlert.steerRequired))
    dm_warning = bool(warning and alert and alert.alert_type.split('/')[0] in ('driverDistracted2', 'driverDistracted3'))
    if self.driver is None:
      # Split keeps the 3X DM renderer in its original position.
      car_x, wheel_x, cy = split_centers(road, self.size)
      rect = rl.Rectangle(car_x - 65, cy - 75, 130, 150)
      rl.draw_circle(int(wheel_x), int(cy), self.size.height / 2, rl.Color(0, 0, 0, 115))
    else:
      top = alert is not None
      rect = status_rect(road, self.size, top, ui_state.sm["driverMonitoringState"].isRHD)
      if not top:
        rl.draw_rectangle_rounded(rect, 0.75, 16, rl.Color(7, 11, 14, 166))
        rl.draw_rectangle_rounded_lines_ex(rect, 0.75, 16, 2, rl.Color(255, 255, 255, 50))
      cx, cy = rect.x + rect.width / 2, rect.y + rect.height / 2
      icon = self.size.driver
      spacing = (rect.width - icon - 30) / 2
      wheel_x = cx + spacing
      if live:
        self.driver.set_warning(dm_warning)
        self.driver.render(rl.Rectangle(cx - spacing - icon / 2, cy - icon / 2, icon, icon))
      else:
        self.driver._reset()

    if live:
      radar = ui_state.sm["radarState"]
      self.long.set_has_lead(fresh("radarState", now) and (radar.leadOne.present or radar.leadTwo.present))
      self.long.render(rect)
    self._draw_wheel(wheel_x, cy, live, warning and not dm_warning, now)

  def _draw_wheel(self, x: float, y: float, live: bool, warning: bool, now: float):
    angle = ui_state.sm['carState'].steeringAngleDeg
    rotation = -angle if live and math.isfinite(angle) else 0.0
    active = live and ui_state.status not in (UIStatus.DISENGAGED, UIStatus.LONG_ONLY) and lateral_active(now)
    status_color = self._status.color(WHEEL_COLORS)
    color = status_color if active else rl.WHITE
    if warning:
      color = PERSON_ORANGE
    alpha = 255 if active or warning else round(255 * DIMMED_ICON_ALPHA)
    src = rl.Rectangle(0, 0, self.size.wheel, self.size.wheel)
    dst = rl.Rectangle(x, y, self.size.wheel, self.size.wheel)
    pivot = rl.Vector2(self.size.wheel / 2, self.size.wheel / 2)
    rl.draw_texture_pro(self.wheel, src, dst, pivot, rotation, rl.Color(color.r, color.g, color.b, alpha))
    if active:
      rl.draw_texture_pro(self.highlight, src, dst, pivot, rotation, rl.WHITE)
