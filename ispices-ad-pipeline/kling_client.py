# -*- coding: utf-8 -*-
"""
kling_client.py
Minimal client for the Kling AI video API.
Handles JWT auth, image-to-video / text-to-video job submission, and polling.

Kling API docs: https://app.klingai.com  (Developer / API section)
If Kling changes its endpoints, update BASE_URL and the paths below.
"""
import time
import json
import base64
import urllib.request
import urllib.error

try:
    import jwt  # PyJWT
except ImportError:
    jwt = None

BASE_URL = "https://api.klingai.com"   # update if your Kling region differs


class KlingError(Exception):
    pass


class KlingClient:
    def __init__(self, access_key, secret_key, model="kling-v1-6", mode="pro"):
        if not access_key or "PUT_YOUR" in str(access_key):
            raise KlingError("Kling access_key missing. Add it to config.yaml.")
        if jwt is None:
            raise KlingError("PyJWT not installed. Run: pip install pyjwt")
        self.access_key = access_key
        self.secret_key = secret_key
        self.model = model
        self.mode = mode

    # ---- auth ----
    def _token(self):
        """Kling uses a short-lived JWT signed with your secret key."""
        now = int(time.time())
        payload = {"iss": self.access_key, "exp": now + 1800, "nbf": now - 5}
        return jwt.encode(payload, self.secret_key, algorithm="HS256",
                          headers={"alg": "HS256", "typ": "JWT"})

    def _headers(self):
        return {"Authorization": f"Bearer {self._token()}",
                "Content-Type": "application/json"}

    def _request(self, method, path, body=None):
        url = BASE_URL + path
        data = json.dumps(body).encode() if body else None
        req = urllib.request.Request(url, data=data, method=method,
                                     headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise KlingError(f"Kling API {e.code}: {e.read().decode()[:300]}")
        except urllib.error.URLError as e:
            raise KlingError(f"Network error reaching Kling: {e}")

    # ---- submit a video job ----
    def submit_shot(self, prompt, negative="", image_path=None,
                    image_tail_path=None, duration=5, aspect_ratio="9:16"):
        """
        Submit one shot. If image_path is given -> image-to-video.
        image_tail_path optionally sets the end frame.
        Returns a task_id.
        """
        body = {
            "model_name": self.model,
            "mode": self.mode,
            "duration": str(duration),
            "aspect_ratio": aspect_ratio,
            "prompt": prompt,
            "negative_prompt": negative,
            "cfg_scale": 0.5,
        }
        if image_path:
            body["image"] = _b64(image_path)
            endpoint = "/v1/videos/image2video"
            if image_tail_path:
                body["image_tail"] = _b64(image_tail_path)
        else:
            endpoint = "/v1/videos/text2video"

        resp = self._request("POST", endpoint, body)
        task_id = (resp.get("data") or {}).get("task_id")
        if not task_id:
            raise KlingError(f"No task_id returned: {resp}")
        return task_id, endpoint

    # ---- poll until done ----
    def wait_for(self, task_id, endpoint, poll_every=15, timeout=900):
        """Poll a task until it succeeds; returns the video URL."""
        waited = 0
        status_path = f"{endpoint}/{task_id}"
        while waited < timeout:
            resp = self._request("GET", status_path)
            data = resp.get("data") or {}
            status = data.get("task_status", "")
            if status == "succeed":
                vids = (data.get("task_result") or {}).get("videos") or []
                if vids and vids[0].get("url"):
                    return vids[0]["url"]
                raise KlingError(f"Task succeeded but no video URL: {resp}")
            if status == "failed":
                raise KlingError(f"Kling task failed: {data.get('task_status_msg')}")
            time.sleep(poll_every)
            waited += poll_every
        raise KlingError(f"Timed out after {timeout}s waiting for task {task_id}")


def _b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def download(url, dest):
    """Download a finished video clip to disk."""
    urllib.request.urlretrieve(url, dest)
    return dest
