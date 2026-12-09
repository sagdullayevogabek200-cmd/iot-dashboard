import os
import json, os, threading
from datetime import datetime, timezone
import paho.mqtt.client as mqtt

BROKER = os.getenv("MQTT_BROKER", "192.168.232.253")
PORT = int(os.getenv("MQTT_PORT", "int(os.getenv("MQTT_PORT", 1883))"))
TOPICS = ["arduino/thermo", "arduino/distance", "arduino/knob", "arduino/movement", "arduino/buttons"]

_lock = threading.Lock()
_state = {"connected": False, "sensors": {t: {"value": None, "timestamp": None} for t in TOPICS}}

def reset_state():
    with _lock:
        _state["connected"] = False
        _state["sensors"] = {t: {"value": None, "timestamp": None} for t in TOPICS}

def get_sensor_state():
    with _lock:
        return {"connected": _state["connected"], "sensors": {k: dict(v) for k, v in _state["sensors"].items()}}

def process_message(topic, payload):
    if topic not in TOPICS or not payload:
        return
    try:
        text = payload.decode("utf-8") if isinstance(payload, (bytes, bytearray)) else str(payload)
    except UnicodeDecodeError:
        return
    text = text.strip()
    if not text:
        return
    try:
        val = json.loads(text)
    except Exception:
        if text.startswith("{") or text.startswith("["):
            return
        try:
            val = int(text)
        except ValueError:
            try:
                val = float(text)
            except ValueError:
                val = text
    with _lock:
        _state["sensors"][topic] = {"value": val, "timestamp": datetime.now(timezone.utc).isoformat()}

def _on_connect(client, userdata, flags, reason_code, properties=None):
    with _lock:
        _state["connected"] = (reason_code == 0)
    for t in TOPICS:
        client.subscribe(t)

def _on_disconnect(client, userdata, flags, reason_code, properties=None):
    with _lock:
        _state["connected"] = False

def _on_message(client, userdata, msg):
    process_message(msg.topic, msg.payload)

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = _on_connect
client.on_disconnect = _on_disconnect
client.on_message = _on_message
try:
    client.connect_async(BROKER, PORT, 60)
    client.loop_start()
except Exception:
    pass
