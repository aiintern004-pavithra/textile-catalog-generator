
import json
import os
import urllib.request
import urllib.error

API_URL = "https://api.openai.com/v1/responses"
MODEL = "gpt-6-luna"

def main():

    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        print("ERROR: OPENAI_API_KEY is missing.")
        return

    payload = {
        "model": MODEL,
        "input": "Write a professional product description for a blue silk saree with a golden zari border.",
        "max_output_tokens": 300
    }

    print("Connecting to OpenAI...")
    print("Endpoint:", API_URL)
    print("Model:", MODEL)
    print("API key exists:", bool(api_key))

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))

            print("\nSUCCESS!")
            print("Response ID:", result.get("id"))

            for item in result.get("output", []):
                for content in item.get("content", []):
                    if content.get("type") == "output_text":
                        print("\nGENERATED TEXT:")
                        print(content.get("text"))

    except urllib.error.HTTPError as error:
        print("\nHTTP ERROR:", error.code)
        print("Reason:", error.reason)
        print("Headers:", error.headers)

        body = error.read().decode("utf-8", errors="replace")

        print("\nERROR RESPONSE:")
        print(body if body else "Server returned an empty response body.")

    except Exception as error:
        print("\nCONNECTION ERROR:", str(error))


if __name__ == "__main__":
    main()
