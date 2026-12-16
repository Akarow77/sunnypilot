"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import base64
import gzip
import json
from unittest.mock import mock_open, patch

from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR as HYUNDAI
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.sunnylink.utils import save_param_from_base64_encoded_string
from openpilot.sunnypilot.system.params_migration import TORQUE_CONTROL_TUNE_MIGRATION_VERSION, _migrate_model_bundle_slots, \
  _migrate_car_platform_bundle, _migrate_torque_control_tune


class TestCarPlatformBundleMigration(OpenpilotTestCase):
  def test_niro_plus_port_preserves_manual_model(self):
    params = Params()
    legacy = {"platform": "KIA_NIRO_PLUS_EV", "make": "Kia", "brand": "hyundai", "model": "Niro Plus EV",
              "year": ["2023", "2024"], "package": "Advanced Smart Cruise Control", "name": "Kia Niro Plus EV 2023-24"}
    for selection in (legacy, {"platform": legacy["platform"]}):
      params.put("CarPlatformBundle", selection, block=True)
      _migrate_car_platform_bundle(params)
      current = params.get("CarPlatformBundle")
      assert current["platform"] == "KIA_NIRO_EV"
      assert current["model"] == "Niro Plus EV"
      assert current["name"].startswith("Kia Niro Plus EV ")
      assert current["platform"] in interfaces
      assert HYUNDAI[current["platform"]] == HYUNDAI.KIA_NIRO_EV
      _migrate_car_platform_bundle(params)
      assert params.get("CarPlatformBundle") == current

  def test_auto_and_current_niros_are_unchanged(self):
    params = Params()
    _migrate_car_platform_bundle(params)
    assert params.get("CarPlatformBundle") is None
    for platform, model in (("KIA_NIRO_EV", "Niro EV"), ("KIA_NIRO_EV", "Niro Plus EV"), ("KIA_NIRO_EV_2ND_GEN", "Niro EV")):
      bundle = {"platform": platform, "model": model, "brand": "hyundai"}
      params.put("CarPlatformBundle", bundle, block=True)
      _migrate_car_platform_bundle(params)
      assert params.get("CarPlatformBundle") == bundle

  def test_original_niro_ev_stays_an_ev(self):
    params = Params()
    params.put("CarPlatformBundle", {"platform": "KIA NIRO EV 2020", "model": "Niro EV"}, block=True)
    _migrate_car_platform_bundle(params)
    current = params.get("CarPlatformBundle")
    assert current["platform"] == "KIA_NIRO_EV"
    assert current["model"] == "Niro EV"

  def test_restore_after_boot_normalizes_before_saving(self):
    params = Params()
    payload = json.dumps({"platform": "KIA_NIRO_PLUS_EV", "brand": "hyundai"}).encode()
    for compressed in (False, True):
      encoded = base64.b64encode(gzip.compress(payload) if compressed else payload).decode()
      save_param_from_base64_encoded_string("CarPlatformBundle", encoded, compressed)
      current = params.get("CarPlatformBundle")
      assert current["platform"] == "KIA_NIRO_EV"
      assert current["model"] == "Niro Plus EV"

  def test_no_plus_catalog_entry_preserves_original_name(self):
    params = Params()
    legacy = {"platform": "KIA_NIRO_PLUS_EV", "name": "Kia Niro Plus EV 2023-24"}
    params.put("CarPlatformBundle", legacy, block=True)
    catalog = {"Kia Niro EV 2019": {"platform": "KIA_NIRO_EV", "model": "Niro EV"}}
    with patch("openpilot.sunnypilot.system.params_migration.open", mock_open(read_data=json.dumps(catalog))):
      _migrate_car_platform_bundle(params)
    assert params.get("CarPlatformBundle") == {**legacy, "platform": "KIA_NIRO_EV"}


class TestModelBundleSlotMigration(OpenpilotTestCase):
  """Pre-split, a chestnut user's big-model selection lived in the single ActiveBundle.
  The migration seeds both slots; per-source validation later drops whichever does not
  match its own manifest."""

  def test_seeds_chestnut_slot_from_active_bundle(self):
    params = Params()
    bundle = {"ref": "big", "minimumSelectorVersion": 18}
    params.put("ModelManager_ActiveBundle", bundle, block=True)
    _migrate_model_bundle_slots(params)
    assert params.get("ModelManager_ActiveBundleChestnut") == bundle
    assert params.get("ModelManager_ActiveBundle") == bundle

  def test_noop_when_chestnut_slot_already_set(self):
    params = Params()
    params.put("ModelManager_ActiveBundle", {"ref": "small"}, block=True)
    params.put("ModelManager_ActiveBundleChestnut", {"ref": "big"}, block=True)
    _migrate_model_bundle_slots(params)
    assert params.get("ModelManager_ActiveBundleChestnut") == {"ref": "big"}

  def test_noop_when_no_selection(self):
    params = Params()
    _migrate_model_bundle_slots(params)
    assert params.get("ModelManager_ActiveBundleChestnut") is None


class TestTorqueControlTuneMigration(OpenpilotTestCase):
  def test_clears_seeded_v0(self):
    params = Params()
    params.put("TorqueControlTune", 0.0, block=True)
    _migrate_torque_control_tune(params)
    assert params.get("TorqueControlTune") is None
    assert params.get("TorqueControlTuneMigrated") == TORQUE_CONTROL_TUNE_MIGRATION_VERSION

  def test_keeps_v0_with_enforce_torque(self):
    params = Params()
    params.put_bool("EnforceTorqueControl", True, block=True)
    params.put("TorqueControlTune", 0.0, block=True)
    _migrate_torque_control_tune(params)
    assert params.get("TorqueControlTune") == 0.0
    assert params.get("TorqueControlTuneMigrated") == TORQUE_CONTROL_TUNE_MIGRATION_VERSION

  def test_keeps_v1(self):
    params = Params()
    params.put("TorqueControlTune", 1.0, block=True)
    _migrate_torque_control_tune(params)
    assert params.get("TorqueControlTune") == 1.0

  def test_v0_chosen_after_migration_stays(self):
    params = Params()
    _migrate_torque_control_tune(params)
    params.put("TorqueControlTune", 0.0, block=True)
    _migrate_torque_control_tune(params)
    assert params.get("TorqueControlTune") == 0.0
