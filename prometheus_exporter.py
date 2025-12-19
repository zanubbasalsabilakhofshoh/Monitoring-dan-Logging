import time
import requests

URL = "http://127.0.0.1:8000/predict"
payload = {"features":[1,2,3,4,5,6,7,8,9,10,11,12,13,14]}

while True:
    try:
        r = requests.post(URL, json=payload, timeout=3)
        print(r.status_code, r.text[:80])
    except Exception as e:
        print("error:", e)
    time.sleep(2)
