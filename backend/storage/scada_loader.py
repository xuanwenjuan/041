import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import threading

from ..config import settings


class SCADADataLoader:
    def __init__(self):
        self.connection = None
        self._connected = False
        self._lock = threading.Lock()

    def connect(self) -> bool:
        try:
            import pymysql
            self.connection = pymysql.connect(
                host=settings.MYSQL_HOST,
                port=settings.MYSQL_PORT,
                user=settings.MYSQL_USER,
                password=settings.MYSQL_PASSWORD,
                database=settings.MYSQL_DATABASE,
                cursorclass=pymysql.cursors.DictCursor
            )
            self._connected = True
            self._ensure_tables()
            return True
        except Exception as e:
            print(f"MySQL connection failed: {e}")
            self._connected = False
            return False

    def _ensure_tables(self):
        if not self._connected or not self.connection:
            return
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS scada_measurements (
                        id INT AUTO_INCREMENT PRIMARY KEY,
                        timestamp DATETIME NOT NULL,
                        pv_output FLOAT DEFAULT 0,
                        bess_power FLOAT DEFAULT 0,
                        bess_soc FLOAT DEFAULT 0.5,
                        diesel_output FLOAT DEFAULT 0,
                        flex_load FLOAT DEFAULT 0,
                        total_load FLOAT DEFAULT 0,
                        grid_power FLOAT DEFAULT 0,
                        voltage_pu FLOAT DEFAULT 1.0,
                        frequency FLOAT DEFAULT 50.0,
                        electricity_price FLOAT DEFAULT 1.0,
                        solar_irradiance FLOAT DEFAULT 0,
                        ambient_temperature FLOAT DEFAULT 25.0,
                        INDEX idx_timestamp (timestamp)
                    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """)
                cursor.execute("SELECT COUNT(*) as cnt FROM scada_measurements")
                count = cursor.fetchone()['cnt']
                if count == 0:
                    self._insert_sample_data(cursor)
                self.connection.commit()
        except Exception as e:
            print(f"Table creation warning: {e}")

    def _insert_sample_data(self, cursor):
        base_time = datetime(2025, 6, 1, 0, 0, 0)
        rng = np.random.RandomState(123)
        for hour in range(72):
            ts = base_time + timedelta(hours=hour)
            h = hour % 24
            solar = max(0.0, np.sin((h - 6) * np.pi / 12)) * (0.85 + rng.normal(0, 0.1))
            solar = max(0.0, min(1.0, solar))
            pv_out = solar * 100.0 * (0.9 + rng.normal(0, 0.05))
            load_base = 150.0 * (0.7 + 0.3 * np.sin((h - 8) * np.pi / 12))
            total_load = max(80.0, load_base + rng.normal(0, 12.0))
            flex_load = total_load * (0.4 + rng.normal(0, 0.05))
            if 7 <= h <= 11 or 17 <= h <= 21:
                price = 1.5 + rng.normal(0, 0.1)
            elif h >= 23 or h <= 5:
                price = 0.5 + rng.normal(0, 0.05)
            else:
                price = 1.0 + rng.normal(0, 0.08)
            price = max(0.3, price)
            diesel_out = max(0, total_load * 0.3 + rng.normal(0, 5.0))
            bess_power = rng.normal(0, 15.0)
            bess_soc = 0.3 + 0.4 * np.sin(h * np.pi / 12) + rng.normal(0, 0.03)
            bess_soc = max(0.1, min(0.9, bess_soc))
            grid_power = total_load - pv_out - diesel_out + bess_power + rng.normal(0, 5.0)
            voltage = 1.0 + rng.normal(0, 0.01)
            voltage = max(0.92, min(1.08, voltage))
            frequency = 50.0 + rng.normal(0, 0.03)
            cursor.execute("""
                INSERT INTO scada_measurements
                (timestamp, pv_output, bess_power, bess_soc, diesel_output,
                 flex_load, total_load, grid_power, voltage_pu, frequency,
                 electricity_price, solar_irradiance, ambient_temperature)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (ts, float(pv_out), float(bess_power), float(bess_soc), float(diesel_out),
                  float(flex_load), float(total_load), float(grid_power), float(voltage),
                  float(frequency), float(price), float(solar), float(25 + rng.normal(0, 3))))

    def load_data(self, start_time: str = None, end_time: str = None, limit: int = 1000) -> List[Dict[str, Any]]:
        if not self._connected:
            if not self.connect():
                return []
        try:
            with self.connection.cursor() as cursor:
                query = "SELECT * FROM scada_measurements"
                conditions = []
                params = []
                if start_time:
                    conditions.append("timestamp >= %s")
                    params.append(start_time)
                if end_time:
                    conditions.append("timestamp <= %s")
                    params.append(end_time)
                if conditions:
                    query += " WHERE " + " AND ".join(conditions)
                query += " ORDER BY timestamp ASC"
                if limit:
                    query += f" LIMIT {limit}"
                cursor.execute(query, params)
                rows = cursor.fetchall()
                return rows
        except Exception as e:
            print(f"Load SCADA data failed: {e}")
            return []

    def load_as_training_data(self, start_time: str = None, end_time: str = None,
                              limit: int = 1000) -> List[Dict[str, np.ndarray]]:
        raw_data = self.load_data(start_time, end_time, limit)
        if not raw_data:
            return []
        training_samples = []
        for row in raw_data:
            obs = np.array([
                float(row.get('solar_irradiance', 0.0)),
                float(row.get('electricity_price', 1.0)),
                float(row.get('total_load', 150.0)),
                float(row.get('bess_soc', 0.5)),
                float(row.get('timestamp', datetime.now()).hour if isinstance(row.get('timestamp'), datetime) else 0) / 24.0,
                0.0,
                100.0,
                500.0,
                200.0,
                150.0
            ], dtype=np.float32)
            actions = {
                "pv": np.array([float(row.get('pv_output', 0.0)) / 100.0], dtype=np.float32),
                "bess": np.array([float(row.get('bess_power', 0.0)) / 50.0], dtype=np.float32),
                "diesel": np.array([float(row.get('diesel_output', 0.0)) / 200.0], dtype=np.float32),
                "flex_load": np.array([
                    (float(row.get('flex_load', 150.0)) - 100.0) / 150.0
                ], dtype=np.float32),
            }
            reward_components = {
                "grid_cost": float(row.get('grid_power', 0.0)) * float(row.get('electricity_price', 1.0)),
                "fuel_cost": float(row.get('diesel_output', 0.0)) * 0.3,
                "voltage_dev": abs(float(row.get('voltage_pu', 1.0)) - 1.0) * 20.0
            }
            reward = -(reward_components["grid_cost"] + reward_components["fuel_cost"] + reward_components["voltage_dev"])
            training_samples.append({
                "observation": obs,
                "actions": actions,
                "reward": float(reward),
                "timestamp": str(row.get('timestamp', '')),
                "raw": row
            })
        return training_samples

    def get_data_summary(self) -> Dict[str, Any]:
        if not self._connected:
            if not self.connect():
                return {"connected": False}
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("SELECT COUNT(*) as cnt FROM scada_measurements")
                count = cursor.fetchone()['cnt']
                cursor.execute("SELECT MIN(timestamp) as min_ts, MAX(timestamp) as max_ts FROM scada_measurements")
                time_range = cursor.fetchone()
                return {
                    "connected": True,
                    "record_count": count,
                    "time_range": {
                        "start": str(time_range['min_ts']),
                        "end": str(time_range['max_ts'])
                    }
                }
        except Exception as e:
            return {"connected": False, "error": str(e)}

    def close(self):
        if self.connection:
            try:
                self.connection.close()
            except:
                pass
            self._connected = False
