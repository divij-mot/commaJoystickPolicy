#!/usr/bin/env python3
"""Patched joystickd — accepts raw physical units instead of normalized [-1,1].

axes[0] = aEgo (m/s²), axes[1] = curvature (1/m)

scp joystickd_patched.py comma:/data/openpilot/tools/joystick/joystickd.py
"""

import math
import numpy as np

from cereal import messaging, car
from opendbc.car.vehicle_model import VehicleModel
from openpilot.common.realtime import DT_CTRL, Ratekeeper
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog

LongCtrlState = car.CarControl.Actuators.LongControlState


def joystickd_thread():
  params = Params()
  cloudlog.info("joystickd is waiting for CarParams")
  CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)
  VM = VehicleModel(CP)

  sm = messaging.SubMaster(['carState', 'onroadEvents', 'liveParameters', 'selfdriveState', 'testJoystick'], frequency=1. / DT_CTRL)
  pm = messaging.PubMaster(['carControl', 'controlsState'])

  rk = Ratekeeper(100, print_delay_threshold=None)
  while 1:
    sm.update(0)

    cc_msg = messaging.new_message('carControl')
    cc_msg.valid = True
    CC = cc_msg.carControl
    CC.enabled = sm['selfdriveState'].enabled
    CC.latActive = sm['selfdriveState'].active and not sm['carState'].steerFaultTemporary and not sm['carState'].steerFaultPermanent
    CC.longActive = CC.enabled and not any(e.overrideLongitudinal for e in sm['onroadEvents']) and CP.openpilotLongitudinalControl
    CC.cruiseControl.cancel = sm['carState'].cruiseState.enabled and (not CC.enabled or not CP.pcmCruise)
    CC.hudControl.leadDistanceBars = 2

    actuators = CC.actuators

    should_reset_joystick = sm.recv_frame['testJoystick'] == 0 or (sm.frame - sm.recv_frame['testJoystick'])*DT_CTRL > 0.2
    joystick_axes = sm['testJoystick'].axes if not should_reset_joystick else [0.0, 0.0]

    if CC.longActive:
      actuators.accel = float(np.clip(joystick_axes[0], -4.0, 4.0))
      actuators.longControlState = LongCtrlState.pid if sm['carState'].vEgo > CP.vEgoStopping else LongCtrlState.stopping
      CC.cruiseControl.resume = actuators.accel > 0.0

    if CC.latActive:
      curvature = float(np.clip(joystick_axes[1], -0.6, 0.6))
      vEgo = sm['carState'].vEgo
      roll = sm['liveParameters'].roll

      actuators.steeringAngleDeg = math.degrees(VM.get_steer_from_curvature(-curvature, vEgo, roll))
      actuators.curvature = curvature
      max_curvature = 3.0 / max(vEgo ** 2, 5)
      actuators.torque = float(np.clip(curvature / max_curvature, -1, 1)) if max_curvature > 0 else 0.0

    pm.send('carControl', cc_msg)

    cs_msg = messaging.new_message('controlsState')
    cs_msg.valid = True
    cs_msg.controlsState.lateralControlState.init('debugState')
    lp = sm['liveParameters']
    steer_angle_without_offset = math.radians(sm['carState'].steeringAngleDeg - lp.angleOffsetDeg)
    cs_msg.controlsState.curvature = -VM.calc_curvature(steer_angle_without_offset, sm['carState'].vEgo, lp.roll)
    pm.send('controlsState', cs_msg)

    rk.keep_time()


if __name__ == "__main__":
  joystickd_thread()
