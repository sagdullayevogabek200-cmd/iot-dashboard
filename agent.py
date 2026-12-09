import json, os, subprocess, sys
from pathlib import Path
import numpy as np, requests
from bs4 import BeautifulSoup

OLLAMA_URL = "http://127.0.0.1:11434"
EMBED_MODEL = "nomic-embed-text"
CODING_MODEL = "ollama_chat/qwen2.5-coder:3b"
DATABASE = Path("knowledge.json")
CONTEXT = Path("rag_context.md")
CHUNK_SIZE, TOP_K, MAX_ATTEMPTS = 1200, 4, 3
MQTT_BROKER = "192.168.232.253"
MQTT_PORT = 1883
MQTT_TOPICS = ["arduino/thermo", "arduino/distance", "arduino/knob", "arduino/movement", "arduino/buttons"]
APP_FILES = ["app.py", "mqtt_client.py", "templates/index.html"]
TEST_FILES = ["test_app.py"]

DEFAULT_PROMPT = """Build a real-time IoT monitoring web dashboard using Flask and paho-mqtt.
1. mqtt_client.py: Connect to MQTT broker (default 192.168.232.253, port 1883, overridable via MQTT_BROKER and MQTT_PORT env vars) using CallbackAPIVersion.VERSION2, connect_async, and loop_start. Subscribe to arduino/thermo, arduino/distance, arduino/knob, arduino/movement, arduino/buttons. Use threading.Lock to safely store value, timestamp, and connected status. Handle malformed JSON/invalid payloads safely without crashing; ignore unsupported topics. Provide process_message(topic, payload), get_sensor_state(), and reset_state().
2. app.py: Serve GET / with render_template('index.html') and GET /api/data returning jsonify(get_sensor_state()).
3. templates/index.html: Display live cards for all 5 sensors and connection status, polling /api/data every 1000ms with fetch()."""
DOCUMENTATION = ["https://eclipse.dev/paho/files/paho.mqtt.python/html/client.html", "https://docs.python.org/3.12/library/json.html", "https://docs.python.org/3.12/library/threading.html", "https://flask.palletsprojects.com/en/stable/quickstart/", "https://flask.palletsprojects.com/en/stable/testing/", "https://docs.pytest.org/en/stable/how-to/assert.html", "https://docs.pytest.org/en/stable/how-to/fixtures.html"]
IOT_REF = "# IoT Reference: 1. paho-mqtt v2 Client(mqtt.CallbackAPIVersion.VERSION2), connect_async, loop_start, subscribe in on_connect to arduino/thermo, arduino/distance, arduino/knob, arduino/movement, arduino/buttons. 2. threading.Lock around sensor_state={'connected': False, 'sensors': {t: {'value': None, 'timestamp': None}}}. Provide process_message, get_sensor_state, reset_state. 3. Decode utf-8 replace, json.loads, fallback int/float/string, ignore empty/invalid bytes or unknown topics. 4. Flask / renders index.html, /api/data returns jsonify(get_sensor_state()). 5. Offline pytest unit tests."

os.chdir(Path(__file__).resolve().parent)
os.environ["OLLAMA_API_BASE"] = OLLAMA_URL

def embed(texts):
    r = requests.post(OLLAMA_URL + "/api/embed", json={"model": EMBED_MODEL, "input": texts}, timeout=300)
    r.raise_for_status()
    return r.json()["embeddings"]

def chunk_and_embed(records, source, text):
    chunks = [text[i:i + CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE - 200)]
    for s in range(0, len(chunks), 16):
        batch = chunks[s:s + 16]
        for c, v in zip(batch, embed(["search_document: " + x for x in batch])):
            records.append({"source": source, "text": c, "embedding": v})

def build_knowledge():
    records = []
    print("Indexing local IoT reference...")
    chunk_and_embed(records, "local://iot_reference.md", IOT_REF)
    for url in DOCUMENTATION:
        print("Downloading:", url)
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")
            for t in soup.select("script, style, nav, header, footer"): t.decompose()
            chunk_and_embed(records, url, (soup.find("main") or soup.body).get_text(" ", strip=True))
        except Exception as e:
            print("Skipped:", url, e)
    DATABASE.write_text(json.dumps(records), encoding="utf-8")
    print("Indexed chunks:", len(records))
def retrieve(task):
    records = json.loads(DATABASE.read_text(encoding="utf-8"))
    q = np.array(embed(["search_query: " + task])[0])
    vecs = np.array([r["embedding"] for r in records])
    scores = (vecs @ q) / (np.linalg.norm(vecs, axis=1) * np.linalg.norm(q) + 1e-12)
    secs = ["# Retrieved Technical Documentation"]
    for idx in np.argsort(scores)[-TOP_K:][::-1]:
        print("Retrieved:", records[idx]["source"])
        secs.append("Source: " + records[idx]["source"] + "\n\n" + records[idx]["text"])
    CONTEXT.write_text("\n\n---\n\n".join(secs), encoding="utf-8")

def run(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    out = res.stdout + res.stderr
    print(out)
    return res.returncode, out

def test_project():
    py = [f for f in APP_FILES + TEST_FILES if f.endswith(".py") and Path(f).exists()]
    if py:
        c, o = run([sys.executable, "-m", "py_compile", *py])
        if c != 0: return c, o
    if Path("test_app.py").exists():
        c, o = run([sys.executable, "-m", "pytest", "-v"])
        if c != 0: return c, o
    if Path("app.py").exists():
        return run([sys.executable, "-c", "from app import app; c=app.test_client(); assert c.get('/').status_code==200; assert c.get('/api/data').status_code==200"])
    return 0, "OK"

def generate_code(task):
    Path("templates").mkdir(exist_ok=True)
    for f in APP_FILES: Path(f).touch(exist_ok=True)
    cmd = ["aider", "--model", CODING_MODEL, "--edit-format", "whole", "--map-tokens", "0", "--no-analytics", "--no-auto-commits", "--no-dirty-commits", "--yes-always", "--read", str(CONTEXT)]
    if Path("test_app.py").exists(): cmd.extend(["--read", "test_app.py"])
    cmd.extend(["--message", task, *APP_FILES])
    return subprocess.run(cmd).returncode

def main():
    if "--index" in sys.argv: build_knowledge(); return
    if "--retrieve" in sys.argv:
        i = sys.argv.index("--retrieve")
        retrieve(sys.argv[i+1] if i+1 < len(sys.argv) else "MQTT Flask threading"); return
    c, s = run(["git", "status", "--porcelain"])
    if c != 0 or s.strip(): print("Start with a clean Git working tree."); return
    if not DATABASE.exists(): build_knowledge()
    task = input("\nPress Enter to generate IoT dashboard (or type custom task): ").strip() or DEFAULT_PROMPT
    retrieve(task)
    prompt = task + "\nUse rag_context.md and pass test_app.py."
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"\nAttempt {attempt}/{MAX_ATTEMPTS}")
        if generate_code(prompt) != 0: return
        c, out = test_project()
        if c == 0: print("\nAll automated checks passed."); break
        prompt = task + "\nFix these errors:\n" + out[-4000:]
    else:
        print("Max attempts reached."); return
    run(["git", "diff", "--", *APP_FILES])
    if input("\nCommit and push changes to GitHub? (y/n): ").lower() == "y":
        for cmd in [["git", "add", *APP_FILES], ["git", "commit", "-m", "RAG agent: IoT dashboard"], ["git", "push", "origin", "main"]]:
            if run(cmd)[0] != 0: return

if __name__ == "__main__": main()
