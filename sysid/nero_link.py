"""Shared CAN connection for the Nero (candleLight adapter via python-can gs_usb, firmware 1.21)."""
import time
import os, sysconfig
import usb.core, usb.backend.libusb1
# Route pyusb to the libusb package's bundled DLL (Windows has no system libusb). The DLL is loaded
# directly because importing the `libusb` package pulls in chardet, which Application Control blocks.
_DLL = os.path.join(sysconfig.get_paths()["purelib"], "libusb", "_platform", "windows", "x86_64", "libusb-1.0.dll")
_BE = usb.backend.libusb1.get_backend(find_library=lambda x: _DLL)
_find = usb.core.find
usb.core.find = lambda *a, **k: _find(*a, **{**k, "backend": k.get("backend") or _BE})
from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW


def connect(wait=1.0):
    cfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V121,
                                interface="gs_usb", channel=0, bitrate=1_000_000,
                                enable_check_can=False)
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()
    time.sleep(wait)          # let feedback frames arrive
    return robot


def joints(robot):
    ja = robot.get_joint_angles()
    return None if ja is None else list(ja.msg)     # copy: SDK updates the list in place


def motor(robot, j):
    m = robot.get_motor_states(j)
    return None if m is None else (m.msg.position, m.msg.velocity, m.msg.current, m.msg.torque, m.timestamp, m.hz)
