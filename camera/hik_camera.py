import os
import sys
import threading
import time
from ctypes import POINTER, byref, c_ubyte, cast, memset, sizeof, WinDLL
from pathlib import Path

import numpy as np

from utils.logger import get_logger


# 设置 DLL 搜索路径（必须在导入前设置）
if getattr(sys, 'frozen', False):
    # PyInstaller 打包环境
    MVS_SDK_DIR = Path(sys._MEIPASS) / "MVS"
else:
    # 开发环境
    MVS_SDK_DIR = Path(__file__).resolve().parent

# 添加 DLL 目录到搜索路径（Windows 专用）
if hasattr(os, 'add_dll_directory'):
    dll_dir = str(MVS_SDK_DIR)
    os.add_dll_directory(dll_dir)

SDK_DIR = Path(__file__).resolve().parent
if str(SDK_DIR) not in sys.path:
    sys.path.append(str(SDK_DIR))

try:
    from CameraParams_const import MV_GIGE_DEVICE, MV_USB_DEVICE
    from CameraParams_header import (
        MV_CC_DEVICE_INFO,
        MV_CC_DEVICE_INFO_LIST,
        MV_FRAME_OUT_INFO_EX,
        MVCC_INTVALUE,
    )
    from MvCameraControl_class import MvCamera
    from MvErrorDefine_const import MV_OK
except Exception as exc:
    MV_OK = 0
    MV_GIGE_DEVICE = 0
    MV_USB_DEVICE = 0
    MV_CC_DEVICE_INFO = None
    MV_CC_DEVICE_INFO_LIST = None
    MV_FRAME_OUT_INFO_EX = None
    MVCC_INTVALUE = None
    MvCamera = None
    SDK_IMPORT_ERROR = exc
else:
    SDK_IMPORT_ERROR = None


class HikCamera:
    def __init__(self, camera_config: dict, camera_id: int = 1):
        self.camera_config = camera_config
        self.camera_id = camera_id
        self.ip = str(camera_config.get("ip") or camera_config.get("hik_ip") or "")
        self.timeout_ms = int(camera_config.get("grab_timeout_ms", 3000))
        self.frame_rate = float(camera_config.get("frame_rate", 1))
        self.reconnect_retries = max(0, int(camera_config.get("reconnect_retries", 3)))
        self.reconnect_interval_ms = max(0, int(camera_config.get("reconnect_interval_ms", 1000)))
        self.capture_retries = max(0, int(camera_config.get("capture_retries", 1)))
        self.logger = get_logger()
        self.lock = threading.Lock()
        self.cam = None
        self.is_open = False
        self.is_grabbing = False
        self.width = 0
        self.height = 0
        self.buffer = None
        self.buffer_size = 0

        if not self.ip:
            raise ValueError("海康相机 IP 未配置")
        if SDK_IMPORT_ERROR is not None:
            raise RuntimeError(f"海康 SDK 导入失败: {SDK_IMPORT_ERROR}")

        self._connect_with_retry("startup")

    def capture(self):
        with self.lock:
            last_error = None
            for attempt in range(self.capture_retries + 1):
                if not self.is_open or not self.is_grabbing:
                    self._connect_with_retry("capture")

                try:
                    return self._capture_once()
                except Exception as exc:
                    last_error = exc
                    self._close_unlocked()

                    if attempt >= self.capture_retries:
                        break

                    self.logger.warning(
                        f"海康相机 {self.camera_id} 采图失败，准备重连后重试 "
                        f"({attempt + 1}/{self.capture_retries}): {exc}"
                    )
                    self._sleep_before_reconnect()

            raise RuntimeError(f"海康相机 {self.camera_id} 重连采图失败: {last_error}")

    def close(self):
        with self.lock:
            self._close_unlocked()

    def _capture_once(self):
        frame_info = MV_FRAME_OUT_INFO_EX()
        memset(byref(frame_info), 0, sizeof(frame_info))

        ret = self.cam.MV_CC_GetImageForBGR(
            self.buffer,
            self.buffer_size,
            frame_info,
            self.timeout_ms,
        )
        if ret != MV_OK:
            raise RuntimeError(f"海康相机 {self.camera_id} 获取图像失败: {self._hex(ret)}")

        width = int(frame_info.nExtendWidth or frame_info.nWidth or self.width)
        height = int(frame_info.nExtendHeight or frame_info.nHeight or self.height)
        image_size = width * height * 3
        image = np.frombuffer(self.buffer, dtype=np.uint8, count=image_size)
        image = image.reshape((height, width, 3)).copy()
        self.logger.info(f"海康相机 {self.camera_id} 采集图像成功: {width}x{height}")
        return image

    def _connect_with_retry(self, reason: str):
        last_error = None
        total_attempts = self.reconnect_retries + 1

        for attempt in range(total_attempts):
            try:
                self._connect()
                if attempt > 0:
                    self.logger.info(
                        f"海康相机 {self.camera_id} 重连成功: {self.ip} "
                        f"({attempt + 1}/{total_attempts}, reason={reason})"
                    )
                return
            except Exception as exc:
                last_error = exc
                self._close_unlocked()

                if attempt >= self.reconnect_retries:
                    break

                self.logger.warning(
                    f"海康相机 {self.camera_id} 连接失败，准备重试 "
                    f"({attempt + 1}/{total_attempts}, reason={reason}): {exc}"
                )
                self._sleep_before_reconnect()

        raise RuntimeError(f"海康相机 {self.camera_id} 连接失败，已重试 {self.reconnect_retries} 次: {last_error}")

    def _close_unlocked(self):
        cam = self.cam
        was_open = self.is_open
        was_grabbing = self.is_grabbing

        self.cam = None
        self.is_open = False
        self.is_grabbing = False
        self.buffer = None
        self.buffer_size = 0
        self.width = 0
        self.height = 0

        if cam is None:
            return

        try:
            if was_grabbing:
                ret = cam.MV_CC_StopGrabbing()
                if ret != MV_OK:
                    self.logger.warning(f"海康相机 {self.camera_id} 停止采集失败: {self._hex(ret)}")

            if was_open:
                ret = cam.MV_CC_CloseDevice()
                if ret != MV_OK:
                    self.logger.warning(f"海康相机 {self.camera_id} 关闭设备失败: {self._hex(ret)}")

            ret = cam.MV_CC_DestroyHandle()
            if ret != MV_OK:
                self.logger.warning(f"海康相机 {self.camera_id} 销毁句柄失败: {self._hex(ret)}")
        except Exception as exc:
            self.logger.warning(f"海康相机 {self.camera_id} 清理连接异常: {exc}")

    def _sleep_before_reconnect(self):
        if self.reconnect_interval_ms > 0:
            time.sleep(self.reconnect_interval_ms / 1000)

    def _connect(self):
        self._close_unlocked()
        device_info = self._find_device_by_ip(self.ip)
        self.cam = MvCamera()

        try:
            ret = self.cam.MV_CC_CreateHandle(device_info)
            if ret != MV_OK:
                raise RuntimeError(f"海康相机 {self.camera_id} 创建句柄失败: {self._hex(ret)}")

            ret = self.cam.MV_CC_OpenDevice()
            if ret != MV_OK:
                raise RuntimeError(f"海康相机 {self.camera_id} 打开设备失败: {self._hex(ret)}")
            self.is_open = True

            if device_info.nTLayerType == MV_GIGE_DEVICE:
                self._set_optimal_packet_size()

            self._set_trigger_off()
            # self._set_frame_rate()
            self._prepare_bgr_buffer()

            ret = self.cam.MV_CC_StartGrabbing()
            if ret != MV_OK:
                raise RuntimeError(f"海康相机 {self.camera_id} 开始采集失败: {self._hex(ret)}")

            self.is_grabbing = True
            self.logger.info(f"海康相机 {self.camera_id} 连接成功: {self.ip}")
        except Exception:
            self._close_unlocked()
            raise

    def _find_device_by_ip(self, ip: str):
        device_list = MV_CC_DEVICE_INFO_LIST()
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, device_list)
        if ret != MV_OK:
            raise RuntimeError(f"枚举海康相机失败: {self._hex(ret)}")
        if device_list.nDeviceNum == 0:
            raise RuntimeError("未发现海康相机")

        for index in range(int(device_list.nDeviceNum)):
            device_info = cast(device_list.pDeviceInfo[index], POINTER(MV_CC_DEVICE_INFO)).contents
            if device_info.nTLayerType != MV_GIGE_DEVICE:
                continue
            current_ip = self._format_gige_ip(device_info.SpecialInfo.stGigEInfo.nCurrentIp)
            if current_ip == ip:
                return device_info

        raise RuntimeError(f"未找到指定 IP 的海康相机: {ip}")

    def _prepare_bgr_buffer(self):
        self.width = self._get_int_value("Width")
        self.height = self._get_int_value("Height")
        self.buffer_size = self.width * self.height * 3
        self.buffer = (c_ubyte * self.buffer_size)()

    def _get_int_value(self, key: str) -> int:
        value = MVCC_INTVALUE()
        memset(byref(value), 0, sizeof(value))
        ret = self.cam.MV_CC_GetIntValue(key, value)
        if ret != MV_OK:
            raise RuntimeError(f"海康相机 {self.camera_id} 读取参数 {key} 失败: {self._hex(ret)}")
        return int(value.nCurValue)

    def _set_optimal_packet_size(self):
        packet_size = self.cam.MV_CC_GetOptimalPacketSize()
        if int(packet_size) <= 0:
            self.logger.warning(f"海康相机 {self.camera_id} 获取最优网络包大小失败: {self._hex(packet_size)}")
            return

        ret = self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", packet_size)
        if ret != MV_OK:
            self.logger.warning(f"海康相机 {self.camera_id} 设置网络包大小失败: {self._hex(ret)}")

    def _set_trigger_off(self):
        ret = self.cam.MV_CC_SetEnumValue("TriggerMode", 0)
        if ret != MV_OK:
            raise RuntimeError(f"海康相机 {self.camera_id} 关闭触发模式失败: {self._hex(ret)}")

    def _set_frame_rate(self):
        ret = self.cam.MV_CC_SetFloatValue("AcquisitionFrameRate", self.frame_rate)
        if ret != MV_OK:
            raise RuntimeError(
                f"海康相机 {self.camera_id} 设置帧率 {self.frame_rate:g} 失败: {self._hex(ret)}"
            )
        self.logger.info(f"海康相机 {self.camera_id} 帧率已设置: {self.frame_rate:g} fps")

    def _format_gige_ip(self, value: int) -> str:
        return ".".join(
            str((int(value) >> shift) & 0xFF)
            for shift in (24, 16, 8, 0)
        )

    def _hex(self, value: int) -> str:
        return hex(int(value) & 0xFFFFFFFF)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
