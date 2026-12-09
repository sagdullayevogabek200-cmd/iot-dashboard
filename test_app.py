import json
import pytest
from app import app
from mqtt_client import process_message, get_sensor_state, reset_state

@pytest.fixture(autouse=True)
def clean_state():
    reset_state()

def test_valid_sensor_messages():
    process_message("arduino/thermo", b'{"temperature": 24.5}')
    process_message("arduino/distance", b"120")
    process_message("arduino/knob", b"512")
    process_message("arduino/movement", b"1")
    process_message("arduino/buttons", b"PRESSED")
    state = get_sensor_state()
    assert state["sensors"]["arduino/thermo"]["value"] == {"temperature": 24.5}
    assert state["sensors"]["arduino/distance"]["value"] == 120
    assert state["sensors"]["arduino/knob"]["value"] == 512
    assert state["sensors"]["arduino/movement"]["value"] == 1
    assert state["sensors"]["arduino/buttons"]["value"] == "PRESSED"

def test_invalid_and_empty_messages():
    process_message("arduino/thermo", b"{bad_json")
    process_message("arduino/distance", b"")
    process_message("arduino/knob", b"\xff\xfe")
    state = get_sensor_state()
    assert state["sensors"]["arduino/thermo"]["value"] is None
    assert state["sensors"]["arduino/distance"]["value"] is None

def test_unsupported_topic_ignored():
    process_message("arduino/unknown_sensor", b"999")
    state = get_sensor_state()
    assert "arduino/unknown_sensor" not in state["sensors"]

def test_flask_routes_and_json_api():
    client = app.test_client()
    res_home = client.get("/")
    assert res_home.status_code == 200
    res_api = client.get("/api/data")
    assert res_api.status_code == 200
    data = res_api.get_json()
    assert "connected" in data
    assert "sensors" in data
    assert set(data["sensors"].keys()) == {
        "arduino/thermo",
        "arduino/distance",
        "arduino/knob",
        "arduino/movement",
        "arduino/buttons",
    }
