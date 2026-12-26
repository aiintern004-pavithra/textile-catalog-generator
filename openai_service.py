
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


# ==========================================
# SERVER CONFIGURATION
# ==========================================

HOST = "127.0.0.1"
PORT = 8001

OPENAI_URL = "https://api.openai.com/v1/responses"
OPENAI_MODEL = "gpt-6-luna"

REQUEST_TIMEOUT = 180


# ==========================================
# OPENAI API TEXT GENERATION
# ==========================================

def generate_openai_text(prompt):

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not configured."
        )

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A valid prompt is required.")

    payload = {
        "model": OPENAI_MODEL,
        "input": prompt.strip(),
        "store": False
    }

    request_data = json.dumps(payload).encode("utf-8")

    request = Request(
        OPENAI_URL,
        data=request_data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        },
        method="POST"
    )

    try:

        print("\n========== OPENAI REQUEST ==========")
        print("Model:", OPENAI_MODEL)
        print("Prompt length:", len(prompt))
        print("Sending request...")
        print("====================================\n")

        with urlopen(
            request,
            timeout=REQUEST_TIMEOUT
        ) as response:

            response_body = response.read().decode(
                "utf-8",
                errors="replace"
            )

            result = json.loads(response_body)

        print("OpenAI HTTP Status: 200")

        # Extract generated text
        generated_parts = []

        for item in result.get("output", []):

            if item.get("type") == "message":

                for content in item.get("content", []):

                    if content.get("type") == "output_text":

                        text = content.get("text", "")

                        if text:
                            generated_parts.append(text)

        generated_text = "\n".join(
            generated_parts
        ).strip()

        if not generated_text:

            raise RuntimeError(
                "OpenAI returned no generated text.\n"
                + json.dumps(result, indent=2)
            )

        print("Text generation successful.")
        print("Generated characters:", len(generated_text))

        return generated_text

    except HTTPError as error:

        error_body = error.read().decode(
            "utf-8",
            errors="replace"
        )

        request_id = error.headers.get(
            "x-request-id",
            "Not available"
        )

        print("\n========== OPENAI API ERROR ==========")
        print("HTTP Status:", error.code)
        print("Reason:", error.reason)
        print("Request ID:", request_id)
        print("Response:", error_body)
        print("=======================================\n")

        raise RuntimeError(
            f"OpenAI HTTP {error.code}: {error_body}"
        )

    except URLError as error:

        print("\n========== CONNECTION ERROR ==========")
        print("Reason:", error.reason)
        print("=======================================\n")

        raise RuntimeError(
            f"Could not connect to OpenAI: {error.reason}"
        )

    except json.JSONDecodeError as error:

        raise RuntimeError(
            f"Invalid JSON response from OpenAI: {error}"
        )


# ==========================================
# HTTP SERVER HANDLER
# ==========================================

class OpenAIHandler(BaseHTTPRequestHandler):

    def send_json(self, data, status=200):

        body = json.dumps(
            data,
            ensure_ascii=False
        ).encode("utf-8")

        self.send_response(status)

        self.send_header(
            "Content-Type",
            "application/json; charset=utf-8"
        )

        self.send_header(
            "Content-Length",
            str(len(body))
        )

        self.send_header(
            "Access-Control-Allow-Origin",
            "*"
        )

        self.send_header(
            "Access-Control-Allow-Methods",
            "GET, POST, OPTIONS"
        )

        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type"
        )

        self.end_headers()

        self.wfile.write(body)

    # ======================================
    # CORS PREFLIGHT
    # ======================================

    def do_OPTIONS(self):

        self.send_json({
            "success": True
        })

    # ======================================
    # HEALTH CHECK
    # ======================================

    def do_GET(self):

        if self.path == "/health":

            self.send_json({
                "status": "ok",
                "service": "Textile Catalog OpenAI Service",
                "model": OPENAI_MODEL,
                "key_configured": bool(
                    os.environ.get(
                        "OPENAI_API_KEY", ""
                    ).strip()
                )
            })

        else:

            self.send_json({
                "success": False,
                "error": "Endpoint not found"
            }, 404)

    # ======================================
    # TEXT GENERATION
    # ======================================

    def do_POST(self):

        if self.path != "/text":

            self.send_json({
                "success": False,
                "error": "Endpoint not found"
            }, 404)

            return

        try:

            content_length = int(
                self.headers.get(
                    "Content-Length", 0
                )
            )

            if content_length <= 0:

                self.send_json({
                    "success": False,
                    "error": "Request body is empty."
                }, 400)

                return

            if content_length > 1024 * 1024:

                self.send_json({
                    "success": False,
                    "error": "Request body is too large."
                }, 413)

                return

            raw_data = self.rfile.read(
                content_length
            )

            data = json.loads(
                raw_data.decode("utf-8")
            )

            prompt = data.get("prompt", "")

            if not isinstance(prompt, str) or not prompt.strip():

                self.send_json({
                    "success": False,
                    "error": "A valid prompt is required."
                }, 400)

                return

            print("\n======================================")
            print("TEXT GENERATION REQUEST RECEIVED")
            print("======================================")

            generated_text = generate_openai_text(
                prompt
            )

            print("\nGeneration completed successfully.")

            self.send_json({
                "success": True,
                "text": generated_text,
                "response": generated_text,
                "model": OPENAI_MODEL
            })

        except json.JSONDecodeError:

            self.send_json({
                "success": False,
                "error": "Invalid JSON request."
            }, 400)

        except Exception as error:

            print("\n========== SERVICE ERROR ==========")
            print("Error type:", type(error).__name__)
            print("Error details:", str(error))
            print("===================================\n")

            self.send_json({
                "success": False,
                "error": str(error)
            }, 502)

    # ======================================
    # SERVER LOGGING
    # ======================================

    def log_message(self, format, *args):

        print(
            "[OPENAI SERVER]",
            format % args
        )


# ==========================================
# START OPENAI SERVICE
# ==========================================

if __name__ == "__main__":

    print("\n")
    print("==========================================")
    print("     TEXTILE CATALOG OPENAI SERVICE")
    print("==========================================")

    print(f"Server URL: http://{HOST}:{PORT}")
    print(f"API Endpoint: {OPENAI_URL}")
    print(f"Model: {OPENAI_MODEL}")

    print(
        "API key configured:",
        bool(
            os.environ.get(
                "OPENAI_API_KEY", ""
            ).strip()
        )
    )

    print("==========================================")
    print("Waiting for requests...")
    print("==========================================\n")

    server = ThreadingHTTPServer(
        (HOST, PORT),
        OpenAIHandler
    )

    try:

        server.serve_forever()

    except KeyboardInterrupt:

        print("\nStopping OpenAI service...")

    finally:

        server.server_close()

        print("OpenAI service stopped.")
