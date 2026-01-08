
from locust import HttpUser, task, between

class WebsiteUser(HttpUser):
    wait_time = between(1, 5)
    token = None

    def on_start(self):
        # Register/Login to get token
        username = "loadtestuser"
        try:
            self.client.post("/register", json={
                "username": username,
                "email": f"{username}@example.com",
                "password": "password"
            })
        except:
            pass # User might exist

        response = self.client.post("/token", data={
            "username": username,
            "password": "password"
        })
        if response.status_code == 200:
            self.token = response.json()["access_token"]

    @task(1)
    def index(self):
        self.client.get("/")

    @task(2)
    def simulate(self):
        if self.token:
            headers = {"Authorization": f"Bearer {self.token}"}
            self.client.get("/investment/simulate?days=30", headers=headers)
