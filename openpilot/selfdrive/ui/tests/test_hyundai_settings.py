"""Regression tests for restored Hyundai and Kia settings."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openpilot.common.parameterized import parameterized
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.vehicle.brands import hyundai


class TestHyundaiSettings(unittest.TestCase):
  @parameterized.expand([
    ("KIA_NIRO_PLUS_EV", 0, False, 0),
    ("KIA_NIRO_EV", -4, True, 0),
    ("KIA_NIRO_EV", 1, True, 1),
    ("KIA_NIRO_EV", 99, True, 0),
  ])
  def test_restored_hyundai_settings_are_safe_to_display(self, platform, tune, visible, selected):
    settings = object.__new__(hyundai.HyundaiSettings)
    settings.longitudinal_tuning_item = Mock()
    state = SimpleNamespace(params={"CarPlatformBundle": {"platform": platform}, "HyundaiLongitudinalTuning": tune},
                            has_longitudinal_control=True, is_offroad=lambda: True)
    with patch.object(hyundai, "ui_state", state):
      settings.update_settings()
    settings.longitudinal_tuning_item.set_visible.assert_called_once_with(visible)
    settings.longitudinal_tuning_item.action_item.set_selected_button.assert_called_once_with(selected)
    assert state.params["HyundaiLongitudinalTuning"] == tune
