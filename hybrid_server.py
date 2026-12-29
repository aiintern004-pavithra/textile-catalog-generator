
import os
import json
import time
import uuid
import base64
import threading

from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


# ============================================================
# CONFIGURATION
# ============================================================

HOST = "127.0.0.1"
PORT = 8002

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
OUTPUT_DIR = BASE_DIR / "outputs"
ENV_FILE = BACKEND_DIR / ".env"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_BACKEND_URL = "http://127.0.0.1:8000"
COMFYUI_URL = "http://127.0.0.1:8188"

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
OPENAI_IMAGES_URL = "https://api.openai.com/v1/images/generations"
OPENAI_IMAGE_EDITS_URL = "https://api.openai.com/v1/images/edits"

DEFAULT_TEXT_MODEL = "gpt-6.3-astra"
DEFAULT_IMAGE_MODEL = "gpt-image-2.5-sunburst"

DEFAULT_CHECKPOINT = "v1-5-pruned-emaonly-fp16.safetensors"

REQUEST_TIMEOUT = 900
COMFYUI_TIMEOUT = 600
MAX_BODY_BYTES = 30 * 1024 * 1024

server_lock = threading.Lock()


# ============================================================
# ENVIRONMENT FILE
# ============================================================

def load_env_file():
    if not ENV_FILE.exists():
        return

    try:
        for line in ENV_FILE.read_text(
            encoding="utf-8-sig"
        ).splitlines():
            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            if key and key not in os.environ:
                os.environ[key] = value

    except Exception as exc:
        print("ENV FILE ERROR:", exc)


load_env_file()


def get_api_key():
    return os.environ.get("OPENAI_API_KEY", "").strip()


def get_text_model():
    return os.environ.get(
        "OPENAI_TEXT_MODEL", DEFAULT_TEXT_MODEL
    ).strip()


def get_image_model():
    return os.environ.get(
        "OPENAI_IMAGE_MODEL", DEFAULT_IMAGE_MODEL
    ).strip()


# ============================================================
# HTTP HELPERS
# ============================================================

def json_response(data):
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def read_json_body(handler):
    length = int(handler.headers.get("Content-Length", 0))

    if length <= 0:
        return {}

    if length > MAX_BODY_BYTES:
        raise ValueError("Request is too large.")

    raw = handler.rfile.read(length)
    body = json.loads(raw.decode("utf-8"))

    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")

    return body


def http_json(
    url,
    payload=None,
    headers=None,
    timeout=REQUEST_TIMEOUT
):
    request_headers = dict(headers or {})
    data = None

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        request_headers["Content-Type"] = "application/json"

    request = Request(
        url,
        data=data,
        headers=request_headers,
        method="POST" if data is not None else "GET"
    )

    with urlopen(request, timeout=timeout) as response:
        response_data = response.read().decode("utf-8")

        if not response_data:
            return {}

        return json.loads(response_data)


def get_error_message(exc):
    if isinstance(exc, HTTPError):
        try:
            error_body = exc.read().decode(
                "utf-8", errors="replace"
            )
        except Exception:
            error_body = str(exc.reason)

        return f"HTTP {exc.code}: {error_body}"

    return str(exc)


# ============================================================
# LOCAL SERVICE HEALTH
# ============================================================

def check_local_health():
    try:
        result = http_json(
            LOCAL_BACKEND_URL + "/health",
            timeout=5
        )
        return {"available": True, "details": result}

    except Exception as exc:
        return {"available": False, "error": str(exc)}


def check_comfyui_direct():
    try:
        result = http_json(
            COMFYUI_URL + "/system_stats",
            timeout=5
        )
        return {"available": True, "details": result}

    except Exception as exc:
        return {"available": False, "error": str(exc)}


# ============================================================
# OPENAI TEXT GENERATION
# ============================================================

def extract_response_text(result):
    if result.get("output_text"):
        return result["output_text"]

    collected = []

    for item in result.get("output", []):
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                collected.append(content.get("text", ""))

    return "\n".join(collected).strip()


def generate_openai_text(prompt, instructions=""):
    api_key = get_api_key()

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. "
            "Configure it in backend/.env."
        )

    model = get_text_model()

    payload = {
        "model": model,
        "instructions": instructions or (
            "You are a professional textile product catalog assistant. "
            "Write accurate, attractive, customer-friendly product "
            "content. Do not invent product specifications."
        ),
        "input": prompt,
        "store": False
    }

    try:
        result = http_json(
            OPENAI_RESPONSES_URL,
            payload,
            headers={"Authorization": f"Bearer {api_key}"}
        )

    except HTTPError as exc:
        message = get_error_message(exc)
        print("OPENAI TEXT ERROR:", message)
        raise RuntimeError(
            f"OpenAI text API {message}"
        ) from exc

    generated_text = extract_response_text(result)

    if not generated_text:
        raise RuntimeError("OpenAI returned no text content.")

    return {
        "success": True,
        "text": generated_text,
        "model": model,
        "provider": "openai"
    }


# ============================================================
# REFERENCE IMAGE DECODING
# ============================================================

def decode_reference_image(body):
    image_value = (
        body.get("reference_image")
        or body.get("image")
        or ""
    )

    if not image_value:
        return None, None

    if not isinstance(image_value, str):
        raise ValueError("Reference image must be a base64 string.")

    mime_type = "image/png"

    if image_value.startswith("data:"):
        if "," not in image_value:
            raise ValueError("Invalid reference image data URL.")

        header, image_value = image_value.split(",", 1)

        if ";base64" not in header:
            raise ValueError("Reference image must be base64 encoded.")

        mime_type = header[5:].split(";")[0]

    if mime_type not in (
        "image/png", "image/jpeg", "image/jpg", "image/webp"
    ):
        raise ValueError("Unsupported reference image format.")

    try:
        image_bytes = base64.b64decode(image_value, validate=True)
    except Exception as exc:
        raise ValueError("Invalid reference image base64 data.") from exc

    if not image_bytes:
        raise ValueError("Reference image is empty.")

    if len(image_bytes) > 20 * 1024 * 1024:
        raise ValueError("Reference image exceeds 20 MB.")

    return image_bytes, mime_type


# ============================================================
# MULTIPART BUILDER
# ============================================================

def build_multipart(fields, image_bytes=None, image_mime="image/png"):
    boundary = "----CatalogStudio" + uuid.uuid4().hex
    parts = []

    for name, value in fields.items():
        part = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n'
            f"\r\n{value}\r\n"
        )
        parts.append(part.encode("utf-8"))

    if image_bytes:
        subtype = image_mime.split("/")[-1].lower()

        if subtype == "jpg":
            subtype = "jpeg"

        extension = "jpg" if subtype == "jpeg" else subtype
        filename = "reference-image." + extension

        header = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image[]"; '
            f'filename="{filename}"\r\n'
            f"Content-Type: image/{subtype}\r\n"
            f"\r\n"
        )

        parts.append(header.encode("utf-8"))
        parts.append(image_bytes)
        parts.append(b"\r\n")

    parts.append(f"--{boundary}--\r\n".encode("utf-8"))

    return boundary, b"".join(parts)


# ============================================================
# OPENAI IMAGE GENERATION AND EDITING
# ============================================================

def call_openai_image_api(prompt, body):
    api_key = get_api_key()

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. "
            "Configure it in backend/.env."
        )

    model = get_image_model()
    width = int(body.get("width", 1024))
    height = int(body.get("height", 1536))

    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")

    if width == height:
        size = "1024x1024"
    elif width > height:
        size = "1536x1024"
    else:
        size = "1024x1536"

    reference_bytes, reference_mime = decode_reference_image(body)

    fields = {
        "model": model,
        "prompt": prompt,
        "size": size,
        "quality": "high",
        "n": 1
    }

    headers = {"Authorization": f"Bearer {api_key}"}

    if reference_bytes:
        boundary, multipart_body = build_multipart(
            fields, reference_bytes, reference_mime
        )

        headers["Content-Type"] = (
            f"multipart/form-data; boundary={boundary}"
        )

        request = Request(
            OPENAI_IMAGE_EDITS_URL,
            data=multipart_body,
            headers=headers,
            method="POST"
        )

    else:
        headers["Content-Type"] = "application/json"

        request = Request(
            OPENAI_IMAGES_URL,
            data=json.dumps(fields).encode("utf-8"),
            headers=headers,
            method="POST"
        )

    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            result = json.loads(response.read().decode("utf-8"))

    except HTTPError as exc:
        message = get_error_message(exc)
        print("OPENAI IMAGE ERROR:", message)
        raise RuntimeError(
            f"OpenAI image API {message}"
        ) from exc

    image_data = result.get("data", [])

    if not image_data:
        raise RuntimeError("OpenAI returned no generated image.")

    encoded_image = image_data[0].get("b64_json")

    if not encoded_image:
        raise RuntimeError("OpenAI response did not contain b64_json.")

    try:
        image_bytes = base64.b64decode(encoded_image, validate=True)
    except Exception as exc:
        raise RuntimeError("Could not decode the generated image.") from exc

    filename = f"openai_catalog_{uuid.uuid4().hex[:10]}.png"
    output_path = OUTPUT_DIR / filename
    output_path.write_bytes(image_bytes)

    print("OPENAI IMAGE SAVED:", output_path)

    return {
        "success": True,
        "provider": "openai",
        "model": model,
        "filename": filename,
        "image_path": str(output_path),
        "image": "data:image/png;base64," + encoded_image
    }


# ============================================================
# COMFYUI IMAGE UPLOAD
# ============================================================

def comfyui_upload_image(image_bytes, mime_type):
    subtype = mime_type.split("/")[-1].lower()

    extension = {
        "jpeg": "jpg",
        "jpg": "jpg",
        "png": "png",
        "webp": "webp"
    }.get(subtype, "png")

    filename = f"catalog_reference_{uuid.uuid4().hex}.{extension}"
    boundary = "----ComfyUI" + uuid.uuid4().hex

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; '
        f'filename="{filename}"\r\n'
        f"Content-Type: {mime_type}\r\n"
        f"\r\n"
    ).encode("utf-8")

    body += image_bytes

    body += (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n'
        f"\r\ntrue\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")

    request = Request(
        COMFYUI_URL + "/upload/image",
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}"
        },
        method="POST"
    )

    with urlopen(request, timeout=60) as response:
        result = json.loads(response.read().decode("utf-8"))

    if not result.get("name"):
        raise RuntimeError(
            "ComfyUI image upload failed: " + json.dumps(result)
        )

    return result["name"]


# ============================================================
# COMFYUI IMG2IMG WORKFLOW
# ============================================================

def build_comfyui_img2img_workflow(
    prompt, reference_filename, width, height
):
    return {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {
                "ckpt_name": DEFAULT_CHECKPOINT
            }
        },
        "2": {
            "class_type": "LoadImage",
            "inputs": {
                "image": reference_filename
            }
        },
        "3": {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["2", 0],
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "center"
            }
        },
        "4": {
            "class_type": "VAEEncode",
            "inputs": {
                "pixels": ["3", 0],
                "vae": ["1", 2]
            }
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": prompt,
                "clip": ["1", 1]
            }
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": (
                    "blurry, low quality, distorted face, "
                    "deformed hands, extra fingers, watermark, "
                    "logo, text, cartoon, duplicate person"
                ),
                "clip": ["1", 1]
            }
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(time.time()) % 2147483647,
                "steps": 28,
                "cfg": 7.0,
                "sampler_name": "dpmpp_2m",
                "scheduler": "karras",
                "denoise": 0.90,
                "model": ["1", 0],
                "positive": ["5", 0],
                "negative": ["6", 0],
                "latent_image": ["4", 0]
            }
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["7", 0],
                "vae": ["1", 2]
            }
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": "TextileCatalog",
                "images": ["8", 0]
            }
        }
    }


# ============================================================
# COMFYUI QUEUE AND OUTPUT
# ============================================================

def queue_comfyui_workflow(workflow):
    result = http_json(
        COMFYUI_URL + "/prompt",
        {"prompt": workflow},
        timeout=60
    )

    prompt_id = result.get("prompt_id")

    if not prompt_id:
        raise RuntimeError(
            "ComfyUI did not return a prompt ID: "
            + json.dumps(result)
        )

    return prompt_id


def wait_for_comfyui_image(prompt_id):
    start = time.time()

    while time.time() - start < COMFYUI_TIMEOUT:
        history = http_json(
            COMFYUI_URL + f"/history/{prompt_id}",
            timeout=15
        )

        prompt_history = history.get(prompt_id, {})
        status = prompt_history.get("status", {})

        if status.get("status_str") == "error":
            raise RuntimeError(
                "ComfyUI generation failed: " + json.dumps(status)
            )

        for node_output in prompt_history.get("outputs", {}).values():
            for image_item in node_output.get("images", []):
                query = urlencode({
                    "filename": image_item.get("filename"),
                    "subfolder": image_item.get("subfolder", ""),
                    "type": image_item.get("type", "output")
                })

                request = Request(COMFYUI_URL + "/view?" + query)

                with urlopen(request, timeout=60) as response:
                    return response.read()

        time.sleep(2)

    raise TimeoutError("ComfyUI image generation timed out.")


# ============================================================
# LOCAL REFERENCE IMAGE GENERATION
# ============================================================

def generate_local_reference_image(prompt, body):
    reference_bytes, reference_mime = decode_reference_image(body)

    if not reference_bytes:
        raise ValueError("A reference image is required.")

    if not check_comfyui_direct()["available"]:
        raise RuntimeError("ComfyUI is offline. Start ComfyUI first.")

    width = int(body.get("width", 512))
    height = int(body.get("height", 768))

    width = max(256, min(width, 1024))
    height = max(256, min(height, 1024))
    width = (width // 8) * 8
    height = (height // 8) * 8

    reference_filename = comfyui_upload_image(
        reference_bytes, reference_mime
    )

    workflow = build_comfyui_img2img_workflow(
        prompt, reference_filename, width, height
    )

    prompt_id = queue_comfyui_workflow(workflow)
    image_bytes = wait_for_comfyui_image(prompt_id)

    filename = f"local_reference_{uuid.uuid4().hex[:10]}.png"
    output_path = OUTPUT_DIR / filename
    output_path.write_bytes(image_bytes)

    encoded_image = base64.b64encode(image_bytes).decode("utf-8")

    print("LOCAL IMAGE SAVED:", output_path)

    return {
        "success": True,
        "provider": "local",
        "model": "ComfyUI Stable Diffusion",
        "filename": filename,
        "image_path": str(output_path),
        "image": "data:image/png;base64," + encoded_image
    }


# ============================================================
# CATALOG IMAGE PROMPT ENHANCEMENT
# ============================================================

def build_catalog_image_prompt(prompt, has_reference):
    website_prompt = str(prompt).strip()

    if not has_reference:
        return (
            "Professional, photorealistic textile fashion catalog "
            "photograph. Show one model wearing the requested outfit. "
            "Keep the entire garment visible, with natural fabric "
            "folds, realistic lighting and a clear face.\n\n"
            "Website product details:\n"
            + website_prompt
        )

    return (
        "Create a professional, photorealistic textile catalog "
        "photograph of one model wearing the garment shown in the "
        "uploaded reference image.\n\n"

        "REFERENCE GARMENT:\n"
        "Use the uploaded image as the primary reference for the "
        "garment's colour, fabric, border, embroidery, motifs, "
        "texture and overall design. Preserve these details as "
        "closely as possible. Do not replace the garment with a "
        "different outfit.\n\n"

        "MODEL AND PRESENTATION:\n"
        "Show the model wearing the garment naturally. Follow the "
        "model type, age and outfit category specified in the "
        "website details. For a saree, show a clearly recognizable "
        "saree drape with the pallu and border visible. Show the "
        "full outfit from head to toe, with a clear face, natural "
        "hands and realistic fabric folds.\n\n"

        "PHOTOGRAPHY:\n"
        "Use professional ecommerce fashion photography, balanced "
        "lighting and the background and camera view requested "
        "in the website details. Keep the garment as the focus.\n\n"

        "WEBSITE PRODUCT DETAILS:\n"
        + website_prompt
    )


# ============================================================
# LOCAL BACKEND PROXY
# ============================================================

def proxy_local_backend(endpoint, body):
    return http_json(
        LOCAL_BACKEND_URL + endpoint,
        payload=body,
        timeout=REQUEST_TIMEOUT
    )


# ============================================================
# HEALTH RESPONSE
# ============================================================

def get_health():
    local = check_local_health()
    comfyui = check_comfyui_direct()
    local_details = local.get("details", {})

    return {
        "success": True,
        "status": "ok",
        "local_backend": local["available"],
        "ollama": (
            local_details.get("ollama", False)
            if local["available"] else False
        ),
        "comfyui": comfyui["available"],
        "openai_configured": bool(get_api_key()),
        "openai_text_model": get_text_model(),
        "openai_image_model": get_image_model(),
        "openai_text_model_configured": bool(get_text_model()),
        "openai_image_model_configured": bool(get_image_model()),
        "message": (
            "Hybrid server is running. OpenAI configuration status "
            "does not guarantee API authorization, billing, "
            "or model access."
        )
    }


# ============================================================
# HTTP HANDLER
# ============================================================

class HybridHandler(BaseHTTPRequestHandler):
    server_version = "TextileCatalogHybrid/1.1"

    def log_message(self, format_string, *args):
        print(
            "[HYBRID]",
            self.address_string(),
            format_string % args
        )

    def add_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header(
            "Access-Control-Allow-Methods", "GET, POST, OPTIONS"
        )
        self.send_header(
            "Access-Control-Allow-Headers", "Content-Type, Authorization"
        )

    def send_json(self, data, status=200):
        encoded = json_response(data)

        try:
            self.send_response(status)
            self.send_header(
                "Content-Type", "application/json; charset=utf-8"
            )
            self.send_header("Content-Length", str(len(encoded)))
            self.add_cors_headers()
            self.end_headers()
            self.wfile.write(encoded)

        except (
            ConnectionAbortedError,
            ConnectionResetError,
            BrokenPipeError
        ):
            self.close_connection = True
            print(
                "[HYBRID] Browser disconnected before receiving "
                "the full response."
            )

    def do_OPTIONS(self):
        self.send_response(204)
        self.add_cors_headers()
        self.end_headers()

    # --------------------------------------------------------
    # GET
    # --------------------------------------------------------

    def do_GET(self):
        path = urlparse(self.path).path

        if path == "/health":
            self.send_json(get_health())
            return

        if path == "/":
            self.send_json({
                "success": True,
                "name": "Textile AI Catalog Studio Hybrid Server",
                "port": PORT,
                "endpoints": ["/health", "/text", "/generate"]
            })
            return

        self.send_json({
            "success": False,
            "error": "Endpoint not found."
        }, 404)

    # --------------------------------------------------------
    # POST
    # --------------------------------------------------------

    def do_POST(self):
        path = urlparse(self.path).path

        try:
            body = read_json_body(self)
            mode = str(body.get("mode", "local")).strip().lower()

            if mode not in ("local", "openai"):
                raise ValueError("Mode must be 'local' or 'openai'.")

            # TEXT GENERATION
            if path == "/text":
                prompt = str(body.get("prompt", "")).strip()

                if not prompt:
                    raise ValueError("Prompt is required.")

                if mode == "local":
                    result = proxy_local_backend("/text", body)
                else:
                    result = generate_openai_text(
                        prompt, body.get("instructions", "")
                    )

                self.send_json(result)
                return

            # IMAGE GENERATION
            if path == "/generate":
                prompt = str(body.get("prompt", "")).strip()

                if not prompt:
                    raise ValueError("Image prompt is required.")

                has_reference = bool(
                    body.get("reference_image") or body.get("image")
                )

                prompt = build_catalog_image_prompt(
                    prompt, has_reference
                )

                body["prompt"] = prompt

                if mode == "openai":
                    result = call_openai_image_api(prompt, body)
                    self.send_json(result)
                    return

                reference_value = (
                    body.get("reference_image") or body.get("image")
                )

                if reference_value:
                    if not server_lock.acquire(blocking=False):
                        self.send_json({
                            "success": False,
                            "error": (
                                "Another local reference image is "
                                "generating. Please wait."
                            )
                        }, 409)
                        return

                    try:
                        result = generate_local_reference_image(
                            prompt, body
                        )
                    finally:
                        server_lock.release()

                else:
                    result = proxy_local_backend("/generate", body)

                self.send_json(result)
                return

            self.send_json({
                "success": False,
                "error": "Endpoint not found."
            }, 404)

        except HTTPError as exc:
            message = get_error_message(exc)
            print("HYBRID UPSTREAM ERROR:", message)

            self.send_json({
                "success": False,
                "error": message
            }, exc.code)

        except URLError as exc:
            message = (
                "Could not connect to a required service: "
                + str(exc.reason)
            )
            print("HYBRID CONNECTION ERROR:", message)

            self.send_json({
                "success": False,
                "error": message
            }, 502)

        except TimeoutError as exc:
            print("HYBRID TIMEOUT:", exc)

            self.send_json({
                "success": False,
                "error": str(exc)
            }, 504)

        except ValueError as exc:
            self.send_json({
                "success": False,
                "error": str(exc)
            }, 400)

        except Exception as exc:
            print("HYBRID SERVER ERROR:", repr(exc))

            self.send_json({
                "success": False,
                "error": str(exc)
            }, 500)


# ============================================================
# START SERVER
# ============================================================

def main():
    print("=" * 60)
    print("TEXTILE AI CATALOG STUDIO - HYBRID SERVER")
    print("=" * 60)
    print("Server URL:", f"http://{HOST}:{PORT}")
    print("Local backend:", LOCAL_BACKEND_URL)
    print("ComfyUI:", COMFYUI_URL)
    print("OpenAI text model:", get_text_model())
    print("OpenAI image model:", get_image_model())
    print("OpenAI API key configured:", bool(get_api_key()))
    print("=" * 60)

    server = ThreadingHTTPServer((HOST, PORT), HybridHandler)

    try:
        print("Hybrid server is running.")
        server.serve_forever()

    except KeyboardInterrupt:
        print("\nStopping hybrid server...")

    finally:
        server.server_close()


if __name__ == "__main__":
    main()
