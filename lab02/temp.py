import json
import requests
from time import perf_counter

url = "http://localhost:11434/api/generate"
headers = {"Content-Type": "application/json"}

prompt = "Napisz czterowersowy wiersz po polsku o krakowskim Smoku Wawelskim."

models = [
    "SpeakLeash/bielik-1.5b-v3.0-instruct:Q8_0",
    "gemma2:2b",
    "SpeakLeash/bielik-7b-instruct-v0.1-gguf:Q8_0",
    "llama3.1:8b",
    "SpeakLeash/bielik-11b-v2.3-instruct:Q8_0",
]
temperatures = [0.1, 0.3, 0.5, 0.7, 1.0]
devices = ["CPU", "GPU"]
response_limits = [512, 1024, 2048]

report = []

for model in models:
    for device in devices:
        for temperature in temperatures:
            for response_limit in response_limits:
                print(
                    f"Generating with model={model}, device={device}, "
                    f"temperature={temperature}, response_limit={response_limit}"
                )
                data = {
                    "model": model,
                    "prompt": prompt,
                    "max_tokens": response_limit,
                    "temperature": temperature,
                    "stream": False,
                }
                if device == "CPU":
                    data["num_gpu"] = 0

                request_start_time = perf_counter()
                response = requests.post(url, headers=headers, data=json.dumps(data))
                result = response.json()
                request_end_time = perf_counter()

                if "response" in result:
                    # print(result["response"])
                    report.append(
                        {
                            "model": model,
                            "device": device,
                            "temperature": temperature,
                            "response_limit": response_limit,
                            "response": result["response"],
                            "duration_seconds": request_end_time - request_start_time,
                        }
                    )
                    print(
                        f"Completed in {request_end_time - request_start_time:.2f} seconds"
                    )
                else:
                    print("No response received")

with open("generation_report.json", "w") as f:
    json.dump(report, f, indent=2)
