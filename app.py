from flask import Flask, jsonify, render_template
from mqtt_client import get_sensor_state

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/data")
def api_data():
    return jsonify(get_sensor_state())

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
