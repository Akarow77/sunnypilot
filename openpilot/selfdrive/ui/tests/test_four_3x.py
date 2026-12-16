"""3X keeps the full road projection and developer data in Compact and Split."""
import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import raylib_nb as rl

from openpilot.cereal import log, messaging
from openpilot.selfdrive.ui.mici.onroad import long_indicator
from openpilot.selfdrive.ui.onroad import augmented_road_view as road
from openpilot.selfdrive.ui.sunnypilot.onroad import alert_renderer, augmented_road_view, four, hud_renderer
from openpilot.selfdrive.ui.sunnypilot.onroad.developer_ui import DeveloperUiState
from openpilot.selfdrive.ui.sunnypilot.ui_state import DrivingIconSize, DrivingLayout
from openpilot.selfdrive.ui.ui_state import UIStatus


class TestFour3X(unittest.TestCase):
  def setUp(self):
    class Messages(dict):
      pass

    keys = ("selfdriveState", "selfdriveStateSP", "radarState", "driverMonitoringState", "carState", "modelV2", "carOutput", "longitudinalPlan", "carControl")
    self.sm = Messages({k: getattr(messaging.new_message(k), k) for k in keys})
    self.sm["pandaStates"] = messaging.new_message("pandaStates", 1).pandaStates
    self.sm["pandaStates"][0].safetyModel = "hyundai"
    self.sm["pandaStates"][0].controlsAllowed = True
    self.sm["carControl"].latActive = True
    self.sm["carState"].cruiseState.enabled = True
    keys = (*keys, "pandaStates")
    self.sm.frame = 22
    self.sm.valid = dict.fromkeys(keys, True)
    self.sm.alive = dict.fromkeys(keys, True)
    self.sm.recv_time = dict.fromkeys(keys, 9.95)
    self.sm.recv_frame = dict.fromkeys(keys, self.sm.frame)
    self.sm["carState"].steeringAngleDeg = -18
    self.state = SimpleNamespace(sm=self.sm, status=UIStatus.ENGAGED, started=True, started_time=8.0, model_confidence=True,
                                 developer_ui=DeveloperUiState.BOTH, rocket_fuel=True, torque_bar=True, driving_layout=DrivingLayout.COMPACT,
                                 driving_icon_size=DrivingIconSize.MEDIUM,
                                 received_since_started=lambda k: self.sm.recv_frame[k] > 5)
    self.addCleanup(patch.stopall)
    for module in (road, augmented_road_view, four, hud_renderer, alert_renderer):
      patch.object(module, 'ui_state', self.state).start()
    patch.object(four.time, 'monotonic', return_value=10.0).start()
    self.alert = patch.object(four, 'get_alert', return_value=None).start()
    self.rect = rl.Rectangle(30, 30, 2100, 1020)
    self.icons = object.__new__(four.FourStatus)
    self.icons.size = four.COMPACT_SIZES[DrivingIconSize.MEDIUM]
    self.icons._started_time = self.state.started_time
    self.icons.driver, self.icons.long = Mock(), Mock()
    self.icons.wheel, self.icons.highlight = object(), object()
    self.icons._status = Mock()
    self.icons._status.color.side_effect = lambda palette: palette[self.state.status]
    self.draw = patch.object(rl, 'draw_texture_pro').start()
    for f in ("draw_rectangle_rounded", "draw_rectangle_rounded_lines_ex", "draw_rectangle_gradient_h", "draw_rectangle_gradient_v"):
      patch.object(rl, f).start()

  def test_no_collision_with_speed_blinkers_confidence_or_both_developer_areas(self):
    flags = (True, False)
    cases = itertools.product((0, 300), DeveloperUiState, four.COMPACT_SIZES.values(), flags, flags, flags, flags)
    for sidebar, mode, sz, confidence, top, rhd, torque in cases:
      with self.subTest(sidebar=sidebar, mode=mode, sz=sz, confidence=confidence, top=top, rhd=rhd, torque=torque):
        rect = rl.Rectangle(30 + sidebar, 30, 2100 - sidebar, 1020)
        self.state.developer_ui, self.state.model_confidence, self.state.torque_bar = mode, confidence, torque
        group = four.status_rect(rect, sz, top, rhd)
        spacing = (group.width - sz.driver - 30) / 2
        self.assertGreater(spacing, sz.wheel / 2 + 24 * sz.long_scale + 6)
        right = rect.x + rect.width - (120 if confidence else 0)
        bottom = rect.y + rect.height - (61 if mode in (DeveloperUiState.BOTTOM, DeveloperUiState.BOTH) else 0)
        self.assertGreaterEqual(group.x, rect.x + 28)
        self.assertLessEqual(group.x + group.width, right)
        self.assertLessEqual(group.y + group.height, bottom)
        if mode in (DeveloperUiState.RIGHT, DeveloperUiState.BOTH):
          self.assertFalse(rl.check_collision_recs(group, rl.Rectangle(right - 230, rect.y + 260, 230, 650)))
        if top:
          self.assertGreaterEqual(group.y, rect.y + 56)
          self.assertLess(group.y + group.height, rect.y + 260)
          self.assertGreater(group.x, rect.x + rect.width / 2 + 230)
        elif torque:
          self.assertLess(group.x + group.width, rect.x + rect.width / 2 - 438)

  def test_split_icons_stay_above_developer_column_clear_of_speed_arrows_and_road_name(self):
    self.state.driving_layout = DrivingLayout.SPLIT
    self.icons.driver = None
    for sidebar, mode, sz, confidence in itertools.product((0, 300), DeveloperUiState, four.SPLIT_SIZES.values(), (False, True)):
      with self.subTest(sidebar=sidebar, mode=mode, sz=sz, confidence=confidence), patch.object(rl, 'draw_circle') as background:
        self.state.developer_ui, self.state.model_confidence = mode, confidence
        rect = rl.Rectangle(30 + sidebar, 30, 2100 - sidebar, 1020)
        self.icons.size = sz
        self.icons.render(rect)
        car = self.icons.long.render.call_args.args[0]
        wheel = self.draw.call_args.args[2]
        right = rect.x + rect.width - (120 if confidence else 0)
        self.assertEqual(wheel.x, right - 132)
        self.assertEqual(wheel.width, sz.wheel)
        self.assertEqual(car.y + car.height / 2, wheel.y)
        self.assertGreater(car.x, rect.x + rect.width / 2 + 230)
        self.assertLess(car.x + car.width, wheel.x - sz.height / 2)
        self.assertGreaterEqual(wheel.y - sz.height / 2, rect.y + 56)
        self.assertLess(wheel.y + sz.height / 2, rect.y + 260)
        self.assertLess(wheel.x + sz.height / 2, right)
        self.assertEqual(background.call_args.args[:3], (wheel.x, wheel.y, sz.height / 2))

  def test_speed_max_and_all_hud_overlays_survive_both_layouts(self):
    h = object.__new__(hud_renderer.HudRendererSP)
    h._rect = self.rect
    h.is_cruise_available = True
    h.set_speed = h.speed_cluster = 115.0
    h._draw_set_speed = Mock()
    names = ('developer_ui', 'road_name_renderer', 'rocket_fuel', 'speed_limit_renderer', 'smart_cruise_control_renderer',
             'turn_signal_controller', 'circular_alerts_renderer', 'speed_renderer', '_torque_bar', '_model_confidence')
    for name in names:
      setattr(h, name, Mock())
    h.speed_renderer.speed = 101.0
    with patch.object(hud_renderer, "get_bottom_dev_ui_offset", return_value=60):
      styles = (DrivingLayout.COMPACT, DrivingLayout.SPLIT)
      for style in styles:
        self.state.driving_layout = style
        h._render(self.rect)
        self.assertEqual(h.speed_renderer.render.call_args.args[0].width, 2100)
        self.assertEqual(h._torque_bar.render.call_args.args[0].height, 960)
        self.assertEqual(h.developer_ui.render.call_args.args[0].width, 1980)
        self.assertEqual(h._model_confidence.render.call_args.args[0].x, 2010)
    self.assertEqual(h._draw_set_speed.call_count, len(styles))
    for name in names:
      self.assertEqual(getattr(h, name).render.call_count, len(styles))
    self.sm.alive["carState"] = False
    h._draw_four_header(self.rect)
    self.assertEqual(h.speed_renderer.render.call_count, len(styles))
    self.assertEqual(h._draw_set_speed.call_count, len(styles))

  def test_bottom_fade_is_lighter_only_for_compact_and_split(self):
    view = augmented_road_view.AugmentedRoadViewSP()
    view._fade_alpha_filter.update = Mock(return_value=1.0)
    for layout in DrivingLayout:
      self.state.driving_layout = layout
      self.state.torque_bar = True
      rl.draw_rectangle_gradient_v.reset_mock()
      view.update_fade_out_bottom_overlay(self.rect)
      bottom = [call.args[-1].a for call in rl.draw_rectangle_gradient_v.call_args_list]
      self.assertEqual(bottom, [20, 110, 210] if layout == DrivingLayout.CLASSIC else [5, 29, 56])
      self.state.torque_bar = False
      rl.draw_rectangle_gradient_v.reset_mock()
      view.update_fade_out_bottom_overlay(self.rect)
      rl.draw_rectangle_gradient_v.assert_not_called()

  def test_header_fade_is_independent_of_right_telemetry(self):
    hud = object.__new__(hud_renderer.HudRendererSP)
    hud._rect = self.rect
    hud.is_cruise_available = False
    hud.speed_renderer = Mock(speed=100.0)
    for layout in (DrivingLayout.COMPACT, DrivingLayout.SPLIT):
      self.state.driving_layout = layout
      for mode in DeveloperUiState:
        self.state.developer_ui = mode
        rl.draw_rectangle_gradient_v.reset_mock()
        rl.draw_rectangle_gradient_h.reset_mock()
        hud._draw_four_header(self.rect)
        bands = [(c.args[-2].a, c.args[-1].a) for c in rl.draw_rectangle_gradient_v.call_args_list]
        self.assertEqual(bands, [(76, 54), (54, 37), (37, 12), (12, 0)])
        if mode in (DeveloperUiState.RIGHT, DeveloperUiState.BOTH):
          self.assertEqual(rl.draw_rectangle_gradient_h.call_args.args[-1].a, 44)
        else:
          rl.draw_rectangle_gradient_h.assert_not_called()

  def test_status_keeps_mads_distinctions_and_rotates_with_steering(self):
    for status, expected, bright in [(UIStatus.ENGAGED, (0, 255, 64), True), (UIStatus.LAT_ONLY, (0, 200, 200), True),
                                     (UIStatus.OVERRIDE, (255, 255, 255), True), (UIStatus.LONG_ONLY, (255, 255, 255), False),
                                     (UIStatus.DISENGAGED, (255, 255, 255), False)]:
      self.state.status = status
      self.draw.reset_mock()
      self.icons.render(self.rect)
      args = self.draw.call_args_list[0].args
      self.assertEqual(args[-2], 18.0)
      color = args[-1]
      self.assertEqual((color.r, color.g, color.b), expected)
      self.assertEqual(color.a == 255, bright)

  def test_incomplete_or_stale_state_never_keeps_a_green_wheel(self):
    for service, attr in itertools.product(("carState", "selfdriveState", "selfdriveStateSP"), ("valid", "alive")):
      getattr(self.sm, attr)[service] = False
      self.icons.render(self.rect)
      self.assertLess(self.draw.call_args.args[-1].a, 100)
      self.assertEqual(self.draw.call_args.args[-2], 0.0)
      getattr(self.sm, attr)[service] = True
    for invalid in (8.9, 11.0, float("nan")):
      self.sm.recv_time["selfdriveStateSP"] = invalid
      self.icons.render(self.rect)
      self.assertLess(self.draw.call_args.args[-1].a, 100)
    self.icons.long.render.assert_not_called()
    self.sm.recv_time["selfdriveStateSP"] = 10.0
    self.sm["carState"].steeringAngleDeg = float('nan')
    self.icons.render(self.rect)
    self.assertEqual(self.draw.call_args.args[-2], 0.0)
    self.icons.long.render.assert_called_once()

  def test_mads_wheel_waits_for_lateral_control_even_when_cruise_is_off(self):
    self.state.status = UIStatus.LAT_ONLY
    self.sm["selfdriveStateSP"].mads.available = True
    self.sm["carState"].cruiseState.enabled = False
    panda = self.sm["pandaStates"][0]
    panda.controlsAllowed = False
    panda.safetyModel = "elm327"
    self.icons.render(self.rect)
    self.assertLess(self.draw.call_args.args[-1].a, 100)
    panda.safetyModel = "hyundai"
    self.icons.render(self.rect)
    self.assertLess(self.draw.call_args.args[-1].a, 100)
    panda.controlsAllowedLateral = True
    self.draw.reset_mock()
    self.icons.render(self.rect)
    self.assertEqual(self.draw.call_args_list[0].args[-1].a, 255)
    self.sm["carControl"].latActive = False
    self.icons.render(self.rect)
    self.assertLess(self.draw.call_args.args[-1].a, 100)
    self.sm["carControl"].latActive = True
    self.sm["carState"].steerFaultTemporary = True
    self.icons.render(self.rect)
    self.assertLess(self.draw.call_args.args[-1].a, 100)

  def test_wheel_dims_on_missing_control_data_without_hiding_driver_icon(self):
    for key in ("carControl", "pandaStates"):
      self.sm.recv_time[key] = 8.5
      self.icons.render(self.rect)
      self.assertLess(self.draw.call_args.args[-1].a, 100)
      self.sm.recv_time[key] = 9.95
    self.assertEqual(self.icons.driver.render.call_count, 2)
    self.sm["pandaStates"] = []
    self.icons.render(self.rect)
    self.assertLess(self.draw.call_args.args[-1].a, 100)

  def test_mads_and_standard_control_use_their_own_permissions(self):
    self.sm["pandaStates"] = messaging.new_message("pandaStates", 2).pandaStates
    unused, car_panda = self.sm["pandaStates"]
    unused.safetyModel = "noOutput"
    car_panda.safetyModel = "hyundai"
    car_panda.controlsAllowed = True
    self.assertTrue(four.lateral_active(10.0))
    self.sm["selfdriveStateSP"].mads.available = True
    self.assertFalse(four.lateral_active(10.0))
    car_panda.controlsAllowedLateral = True
    self.assertTrue(four.lateral_active(10.0))
    car_panda.safetyModel = "elm327"
    self.assertFalse(four.lateral_active(10.0))
    car_panda.safetyModel = "silent"
    self.assertFalse(four.lateral_active(10.0))

  def test_warning_stays_visible_when_steering_is_unavailable(self):
    self.sm["carState"].steerFaultPermanent = True
    self.alert.return_value = SimpleNamespace(size=four.AlertSize.mid, status=four.AlertStatus.userPrompt,
                                             alert_type="steerTempUnavailable/warning")
    self.icons.render(self.rect)
    tint = self.draw.call_args.args[-1]
    orange = four.PERSON_ORANGE
    self.assertEqual((tint.r, tint.g, tint.b, tint.a), (orange.r, orange.g, orange.b, 255))

  def test_lead_is_only_lit_for_live_radar(self):
    self.sm["radarState"].leadOne.present = True
    self.icons.render(self.rect)
    self.icons.long.set_has_lead.assert_called_with(True)
    self.sm.recv_time["radarState"] = 9.0
    self.icons.render(self.rect)
    self.icons.long.set_has_lead.assert_called_with(False)

  def test_following_bars_show_selected_personality_and_stock_cruise_shows_the_dial(self):
    self.state.has_longitudinal_control = True
    with patch.object(long_indicator, 'ui_state', self.state), patch.object(four.gui_app, 'texture', side_effect=lambda path, *a, **kw: path):
      display = four.CompactLongIndicator(self.icons.size.long_scale)
      display.set_should_draw(True)
      display.set_has_lead(True)
      alpha = {}
      display._draw_centered = lambda texture, rect, y, a: alpha.update({texture.split('/')[-1]: a})
      with patch.object(display._status, 'weight', return_value=0.0):
        for i, personality in enumerate(('aggressive', 'standard', 'relaxed'), 1):
          self.sm['selfdriveState'].personality = personality
          self.sm['radarState'].leadOne.dRel = 48.0
          for _ in range(100):
            display._render(self.rect)
          self.assertGreater(alpha['car.png'], 0.8)
          self.assertLess(alpha['speed_dial.png'], 0.01)
          self.assertEqual(sum(alpha[f'distance_{n}.png'] > 0.6 for n in range(1, 4)), i)
        self.state.has_longitudinal_control = False
        for _ in range(100):
          display._render(self.rect)
        self.assertGreater(alpha['speed_dial.png'], 0.8)
        self.assertLess(max(a for name, a in alpha.items() if name != 'speed_dial.png'), 0.01)
        # Steering override and brake pause share the OVERRIDE color even with stock SCC off.
        self.state.status = UIStatus.OVERRIDE
        self.sm["carState"].cruiseState.enabled = False
        display._render(self.rect)
        self.assertLessEqual(alpha['speed_dial.png'], four.DIMMED_ICON_ALPHA + 0.001)
        self.sm["carState"].cruiseState.enabled = True
        display._render(self.rect)
        self.assertGreater(alpha['speed_dial.png'], 0.8)
        self.sm.valid["carState"] = False
        display._render(self.rect)
        self.assertLessEqual(alpha['speed_dial.png'], four.DIMMED_ICON_ALPHA + 0.001)

  def test_driver_alert_moves_lower_group_up_and_full_alert_owns_the_view(self):
    self.icons.size = four.COMPACT_SIZES[DrivingIconSize.LARGE]
    self.icons.render(self.rect)
    self.assertGreater(self.icons.long.render.call_args.args[0].y, 700)
    self.alert.return_value = SimpleNamespace(size=four.AlertSize.mid, status=four.AlertStatus.userPrompt,
                                             alert_type="driverDistracted2/permanent")
    self.icons.render(self.rect)
    self.assertLess(self.icons.long.render.call_args.args[0].y, 160)
    self.icons.driver.set_warning.assert_called_with(True)
    self.alert.return_value.size = four.AlertSize.full
    self.draw.reset_mock()
    self.icons.render(self.rect)
    self.draw.assert_not_called()
    renderer = object.__new__(alert_renderer.AlertRendererSP)
    self.assertIs(renderer._get_alert_rect(self.rect, log.SelfdriveState.AlertSize.full), self.rect)

  def test_malformed_model_and_empty_lead_vectors_skip_only_affected_drawing(self):
    m = object.__new__(four.RoadModel)
    m._started_time = self.state.started_time
    with patch.object(four.ModelRenderer, '_render') as base:
      m._render(self.rect)
      base.assert_not_called()
    self.sm['modelV2'].init("leadsV3", 2)
    m._active = True
    with patch.object(four.ModelRenderer, '_draw_lead_indicator') as draw, patch.object(m, '_update_lead_bars') as bars:
      m._draw_lead_indicator()
      bars.assert_not_called()
      draw.assert_called_once()
      self.sm.recv_time["radarState"] = 3.0
      m._draw_lead_indicator()
      self.assertEqual(len(m._lead_vehicles), 2)
      self.assertFalse(any(lead.chevron for lead in m._lead_vehicles))


if __name__ == '__main__':
  unittest.main()
