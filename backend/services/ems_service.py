import numpy as np
import threading
import time
from typing import Dict, List, Optional, Any
from collections import deque
from pydantic import BaseModel, Field


class EMSAdapter:
    def __init__(self):
        self._lock = threading.Lock()
        self._realtime_telemetry: Dict[str, Any] = {}
        self._telemetry_buffer: deque = deque(maxlen=10000)
        self._setpoints_buffer: deque = deque(maxlen=1000)
        self._last_update_time: Optional[float] = None
        self._ems_connected: bool = False
        self._ems_last_heartbeat: Optional[float] = None
        self._control_mode: str = "ems"

    def receive_telemetry(self, telemetry: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self._last_update_time = time.time()
            self._realtime_telemetry = telemetry
            telemetry["received_at"] = self._last_update_time
            telemetry["_source"] = "ems"
            self._telemetry_buffer.append(telemetry)
            self._ems_connected = True
            self._ems_last_heartbeat = self._last_update_time
            return {
                "status": "received",
                "timestamp": self._last_update_time,
                "fields_count": len(telemetry),
                "fields_received": list(telemetry.keys())
            }

    def receive_setpoints(self, setpoints: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self._last_update_time = time.time()
            record = {
                "timestamp": self._last_update_time,
                "setpoints": setpoints
            }
            self._setpoints_buffer.append(record)
            return {
                "status": "received",
                "timestamp": self._last_update_time,
                "setpoints": setpoints
            }

    def get_latest_telemetry(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._realtime_telemetry.copy() if self._realtime_telemetry else None

    def get_telemetry_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            history = list(self._telemetry_buffer)
            return history[-limit:]

    def get_setpoints_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            history = list(self._setpoints_buffer)
            return history[-limit:]

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            connection_status = "disconnected"
            if self._ems_connected and self._ems_last_heartbeat:
                if now - self._ems_last_heartbeat < 30.0:
                    connection_status = "connected"
                else:
                    connection_status = "stale"
            return {
                        "ems_connected": self._ems_connected,
                        "connection_status": connection_status,
                        "last_heartbeat": self._ems_last_heartbeat,
                        "last_update": self._last_update_time,
                        "telemetry_count": len(self._telemetry_buffer),
                        "setpoints_count": len(self._setpoints_buffer),
                        "control_mode": self._control_mode
                    }

    def extract_observations(self, agent_names: List[str], obs_dim: int) -> Optional[Dict[str, np.ndarray]]:
        with self._lock:
            if not self._realtime_telemetry:
                return None
            t = self._realtime_telemetry

            solar = t.get("solar_irradiance", 0.0)
            price = t.get("electricity_price", 0.0)
            load = t.get("total_load", 0.0)
            soc = t.get("bess_soc", 0.5)
            hour = t.get("hour_of_day", 12.0) / 24.0
            step = t.get("step_of_day", 0.0) / 24.0

            base_obs = np.array([
                solar, price, load, soc, hour, step,
                1.0, 1.0, 1.0, 1.0
            ], dtype=np.float32)

            obs_dict = {}
            for agent in agent_names:
                obs_dict[agent] = base_obs.copy()

            if "pv_rated" in t:
                obs_dict["pv"][6] = float(t["pv_rated"])
            if "bess_capacity" in t:
                obs_dict["bess"][7] = float(t["bess_capacity"])
            if "diesel_rated" in t:
                obs_dict["diesel"][8] = float(t["diesel_rated"])
            if "flex_load_base" in t:
                obs_dict["flex_load"][9] = float(t["flex_load_base"])

            return obs_dict
