"""
Load test for the API's cached path: the requests an analyst's tools would repeat
all day (same universe, same settings) plus status polling and health checks.

The first POST runs the agent once; after that every identical POST is answered
from the run repository. Start the API, warm it with one run, then:

    locust -f loadtests/locustfile.py --host http://localhost:8000 \
        --headless -u 50 -r 10 -t 60s --csv locust_cached
"""

from locust import HttpUser, between, task

BODY = {"universe": ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "KO"], "start_date": "2022-01-01",
        "end_date": "2026-12-04", "max_weight": 0.3}


class Analyst(HttpUser):
    wait_time = between(0.05, 0.2)

    def on_start(self):
        self.run_id = self.client.post("/v1/runs", json=BODY).json()["run_id"]

    @task(5)
    def repeat_same_request(self):
        with self.client.post("/v1/runs", json=BODY, catch_response=True, name="POST /v1/runs (reused)") as r:
            if r.status_code != 200 or not r.json().get("reused"):
                r.failure(f"expected a reused run, got {r.status_code}")

    @task(3)
    def poll_run(self):
        self.client.get(f"/v1/runs/{self.run_id}", name="GET /v1/runs/{id}")

    @task(1)
    def health(self):
        self.client.get("/v1/health")
