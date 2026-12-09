pipeline {
    agent any
    stages {
        stage("Checkout") { steps { checkout scm } }
        stage("Syntax Check") { steps { sh "python3 -m py_compile app.py mqtt_client.py test_app.py" } }
        stage("Automated Tests") { steps { sh "python3 -m venv venv && ./venv/bin/pip install -r requirements.txt && ./venv/bin/pytest -v" } }
        stage("Build Docker Image") { steps { sh "docker build -t iot-monitoring-dashboard ." } }
        stage("Deploy Container") {
            steps {
                sh "docker rm -f iot-dashboard || true"
                sh "docker run -d --name iot-dashboard -p 5000:5000 iot-monitoring-dashboard"
            }
        }
        stage("Verify Availability") {
            steps {
                sh "sleep 3 && curl -f http://localhost:5000/ && curl -f http://localhost:5000/api/data"
            }
        }
    }
}
