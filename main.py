import json
import os
import time
import uuid
import base64
import mimetypes
import threading

from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, urlencode
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

FRONTEND_DIR = BASE_DIR / "frontend"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HOST = "127.0.0.1"
PORT = 8000

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen2.5:3b"

COMFYUI_URL = "http://127.0.0.1:8188"

CHECKPOINT = "v1-5-pruned-emaonly-fp16.safetensors"

DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 768

DEFAULT_STEPS = 28
DEFAULT_CFG = 7.0
DEFAULT_SAMPLER = "dpmpp_2m"
DEFAULT_SCHEDULER = "karras"

REFERENCE_DENOISE = 0.75

GENERATION_TIMEOUT = 600
MAX_BODY_BYTES = 30 * 1024 * 1024

generation_lock = threading.Lock()


# ============================================================
# NEGATIVE PROMPT
# ============================================================

NEGATIVE_PROMPT = """
blurry, out of focus, low quality, low resolution,
pixelated, distorted face, deformed hands, extra fingers,
missing fingers, extra limbs, bad anatomy, bad proportions,
cropped head, cropped feet, incomplete body,
duplicate person, multiple people, watermark, logo,
text, illustration, cartoon, anime, painting, 3d render,
plastic skin, unnatural skin, oversaturated,
incorrect garment, incorrect embroidery, messy background,
unwanted makeup,
revealing clothing, unnatural pose,
cropped face, face outside frame, hidden face,
covered face, blurry face, poorly defined eyes,
asymmetrical eyes, distorted mouth, distorted nose,
deformed facial features, unnatural facial proportions,
extreme head tilt, face in shadow
"""


# ============================================================
# HTTP HELPERS
# ============================================================

def request_json(url, data=None, timeout=60):
    headers = {
        "Content-Type": "application/json"
    }

    payload = None

    if data is not None:
        payload = json.dumps(data).encode("utf-8")

    req = Request(
        url,
        data=payload,
        headers=headers
    )

    with urlopen(req, timeout=timeout) as response:
        return json.loads(
            response.read().decode("utf-8")
        )


def request_bytes(url, timeout=60):
    with urlopen(url, timeout=timeout) as response:
        return response.read()


def service_available(url):
    try:
        with urlopen(url, timeout=5) as response:
            return response.status == 200
    except Exception:
        return False


def image_to_base64(image_bytes, mime_type="image/png"):
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


# ============================================================
# OLLAMA TEXT GENERATION
# ============================================================

def generate_ollama_text(prompt, json_mode=False):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.5,
            "num_predict": 1500 if json_mode else 500
        }
    }

    # Ask Ollama to return a JSON object for catalog generation.
    if json_mode:
        payload["format"] = "json"
        payload["options"]["temperature"] = 0.2

    print("\nGENERATING CATALOG TEXT")
    print("JSON mode:", json_mode)

    result = request_json(
        f"{OLLAMA_URL}/api/generate",
        payload,
        timeout=300
    )

    text = result.get("response", "").strip()

    if not text:
        raise RuntimeError("Ollama returned an empty response.")

    if json_mode:
        try:
            catalog = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Ollama returned incomplete catalog JSON. "
                "Try generating the catalog again."
            ) from exc

        if not isinstance(catalog, dict):
            raise RuntimeError("Ollama did not return a catalog object.")

        if not catalog.get("title") or not catalog.get("description"):
            raise RuntimeError(
                "Ollama returned a catalog without a title or description."
            )

        print("CATALOG JSON RECEIVED SUCCESSFULLY")

    return text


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
        raise ValueError(
            "Reference image must be a base64 string."
        )

    mime_type = "image/png"

    if image_value.startswith("data:"):
        if "," not in image_value:
            raise ValueError(
                "Invalid reference image data URL."
            )

        header, image_value = image_value.split(",", 1)

        if ";base64" not in header:
            raise ValueError(
                "Reference image must be base64 encoded."
            )

        mime_type = header[5:].split(";")[0].lower()

    if mime_type not in (
        "image/png",
        "image/jpeg",
        "image/jpg",
        "image/webp"
    ):
        raise ValueError(
            "Unsupported reference image format."
        )

    try:
        image_bytes = base64.b64decode(
            image_value,
            validate=True
        )
    except Exception as exc:
        raise ValueError(
            "Invalid reference image base64 data."
        ) from exc

    if not image_bytes:
        raise ValueError("Reference image is empty.")

    if len(image_bytes) > 20 * 1024 * 1024:
        raise ValueError(
            "Reference image exceeds 20 MB."
        )

    return image_bytes, mime_type


# ============================================================
# COMFYUI REFERENCE IMAGE UPLOAD
# ============================================================

def comfyui_upload_image(image_bytes, mime_type):
    subtype = mime_type.split("/")[-1].lower()

    extension = {
        "jpeg": "jpg",
        "jpg": "jpg",
        "png": "png",
        "webp": "webp"
    }.get(subtype, "png")

    filename = (
        f"catalog_reference_{uuid.uuid4().hex}.{extension}"
    )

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
            "Content-Type": (
                f"multipart/form-data; boundary={boundary}"
            )
        },
        method="POST"
    )

    with urlopen(request, timeout=60) as response:
        result = json.loads(
            response.read().decode("utf-8")
        )

    if not result.get("name"):
        raise RuntimeError(
            "ComfyUI image upload failed: "
            + json.dumps(result)
        )

    print("REFERENCE IMAGE UPLOADED:", result["name"])

    return result["name"]


# ============================================================
# PRODUCT PROMPT BUILDER
# ============================================================

def build_image_prompt(product_prompt):
    product_prompt = str(product_prompt or "").strip()

    if not product_prompt:
        raise ValueError("Product prompt is required.")

    photography_prompt = """
Photorealistic professional textile fashion catalog photograph,
full body fashion photography, head to toe composition,
single model, entire garment visible,
clear sharp facial features, detailed eyes,
natural facial features, natural skin texture,
realistic fabric texture, accurate garment construction,
detailed embroidery, natural fabric folds,
sharp focus on face and garment,
soft professional studio lighting,
even lighting on the face,
elegant neutral studio background,
premium commercial clothing advertisement,
high quality ecommerce product photography,
natural confident standing pose,
balanced composition, realistic proportions,
model looking towards the camera,
entire head and hair inside the frame,
comfortable space above the head,
both feet visible,
camera at a suitable distance for full body photography.
"""

    return f"""
{product_prompt}

PRODUCT ACCURACY:
Keep the garment consistent with the supplied product description.
Preserve the original garment color, fabric, embroidery,
neckline, sleeves, border design and garment length.
Do not redesign the garment.
Do not add unnecessary accessories.

PHOTOGRAPHY:
{photography_prompt}
""".strip()


def build_negative_prompt(extra_negative=""):
    extra_negative = str(extra_negative or "").strip()

    if extra_negative:
        return NEGATIVE_PROMPT.strip() + ", " + extra_negative

    return NEGATIVE_PROMPT.strip()


# ============================================================
# COMFYUI TEXT TO IMAGE WORKFLOW
# ============================================================

def create_workflow(
    prompt,
    negative_prompt,
    width,
    height,
    steps,
    cfg,
    seed
):
    workflow = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {
                "ckpt_name": CHECKPOINT
            }
        },

        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": prompt,
                "clip": ["1", 1]
            }
        },

        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": negative_prompt,
                "clip": ["1", 1]
            }
        },

        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": width,
                "height": height,
                "batch_size": 1
            }
        },

        "5": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": DEFAULT_SAMPLER,
                "scheduler": DEFAULT_SCHEDULER,
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0]
            }
        },

        "6": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["5", 0],
                "vae": ["1", 2]
            }
        },

        "7": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": "textile_catalog",
                "images": ["6", 0]
            }
        }
    }

    return workflow


# ============================================================
# COMFYUI REFERENCE IMAGE WORKFLOW
# ============================================================

def create_reference_workflow(
    prompt,
    negative_prompt,
    reference_filename,
    width,
    height,
    steps,
    cfg,
    seed,
    denoise=REFERENCE_DENOISE
):
    workflow = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {
                "ckpt_name": CHECKPOINT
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
                "crop": "disabled"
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
                "text": negative_prompt,
                "clip": ["1", 1]
            }
        },

        "7": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": DEFAULT_SAMPLER,
                "scheduler": DEFAULT_SCHEDULER,
                "denoise": denoise,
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
                "filename_prefix": "textile_reference_catalog",
                "images": ["8", 0]
            }
        }
    }

    return workflow


# ============================================================
# COMFYUI IMAGE GENERATION
# ============================================================

def generate_comfy_image(
    prompt,
    width=DEFAULT_WIDTH,
    height=DEFAULT_HEIGHT,
    negative_prompt="",
    steps=DEFAULT_STEPS,
    cfg=DEFAULT_CFG,
    reference_image=None
):
    seed = int(uuid.uuid4().int % (2**32))

    width = max(256, min(1024, int(width)))
    height = max(256, min(1024, int(height)))

    width = (width // 8) * 8
    height = (height // 8) * 8

    steps = max(10, min(50, int(steps)))
    cfg = max(1.0, min(15.0, float(cfg)))

    final_prompt = build_image_prompt(prompt)
    final_negative = build_negative_prompt(negative_prompt)

    # ----------------------------------------
    # REFERENCE IMAGE + PROMPT
    # ----------------------------------------

    if reference_image:
        reference_bytes, reference_mime = decode_reference_image({
            "reference_image": reference_image
        })

        reference_filename = comfyui_upload_image(
            reference_bytes,
            reference_mime
        )

        final_prompt = f"""
{final_prompt}

REFERENCE GARMENT:
Use the uploaded saree image as the garment reference.
A single fashion model wearing the referenced saree.
Preserve the saree fabric, original color, border,
embroidery, patterns and pallu design as closely as possible.
The model is wearing the saree in a traditional draped style.
The saree is the main product being advertised.
Keep the model's face clearly visible.
Full body composition with the entire head inside the frame.
""".strip()

        workflow = create_reference_workflow(
            prompt=final_prompt,
            negative_prompt=final_negative,
            reference_filename=reference_filename,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            denoise=REFERENCE_DENOISE
        )

        generation_mode = "reference_and_prompt"

    # ----------------------------------------
    # PROMPT ONLY
    # ----------------------------------------

    else:
        workflow = create_workflow(
            prompt=final_prompt,
            negative_prompt=final_negative,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed
        )

        generation_mode = "prompt_only"

    print("\n========================================")
    print("GENERATING TEXTILE CATALOG IMAGE")
    print("========================================")
    print("Mode:", generation_mode)
    print("Width:", width)
    print("Height:", height)
    print("Steps:", steps)
    print("Seed:", seed)
    print("\nPROMPT:")
    print(final_prompt)

    result = request_json(
        f"{COMFYUI_URL}/prompt",
        {
            "prompt": workflow,
            "client_id": str(uuid.uuid4())
        },
        timeout=60
    )

    prompt_id = result.get("prompt_id")

    if not prompt_id:
        raise RuntimeError(
            f"ComfyUI rejected the workflow: {result}"
        )

    print("ComfyUI Prompt ID:", prompt_id)

    start_time = time.time()

    while time.time() - start_time < GENERATION_TIMEOUT:

        history = request_json(
            f"{COMFYUI_URL}/history/{prompt_id}",
            timeout=30
        )

        if prompt_id in history:

            job = history[prompt_id]

            status = job.get("status", {})

            if status.get("status_str") == "error":
                raise RuntimeError(
                    f"ComfyUI generation error: {status}"
                )

            outputs = job.get("outputs", {})

            for node_output in outputs.values():

                images = node_output.get("images", [])

                if images:

                    image_info = images[0]

                    query = urlencode({
                        "filename": image_info["filename"],
                        "subfolder": image_info.get(
                            "subfolder", ""
                        ),
                        "type": image_info.get(
                            "type", "output"
                        )
                    })

                    image_bytes = request_bytes(
                        f"{COMFYUI_URL}/view?{query}"
                    )

                    filename = f"catalog_{uuid.uuid4().hex}.png"

                    output_path = OUTPUT_DIR / filename

                    output_path.write_bytes(image_bytes)

                    print("Image saved:", output_path)

                    # Return the generated image itself to the website.
                    image_data = image_to_base64(image_bytes)

                    return {
                        "success": True,
                        "image": image_data,
                        "image_url": image_data,
                        "filename": filename,
                        "seed": seed,
                        "prompt": final_prompt,
                        "generation_mode": generation_mode
                    }

        time.sleep(2)

    raise TimeoutError(
        "Image generation timed out. Check ComfyUI."
    )


# ============================================================
# HEALTH CHECK
# ============================================================

def get_health():
    ollama_status = service_available(
        f"{OLLAMA_URL}/api/tags"
    )

    comfyui_status = service_available(
        f"{COMFYUI_URL}/system_stats"
    )

    return {
        "status": "ok",
        "ollama": ollama_status,
        "comfyui": comfyui_status,
        "ollama_model": OLLAMA_MODEL,
        "checkpoint": CHECKPOINT
    }


# ============================================================
# HTTP SERVER
# ============================================================

class CatalogHandler(SimpleHTTPRequestHandler):

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args,
            directory=str(FRONTEND_DIR),
            **kwargs
        )

    def end_headers(self):
        self.send_header(
            "Access-Control-Allow-Origin", "*"
        )

        self.send_header(
            "Access-Control-Allow-Methods",
            "GET, POST, OPTIONS"
        )

        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type"
        )

        super().end_headers()

    def send_json(self, data, status=200):
        response = json.dumps(data).encode("utf-8")

        self.send_response(status)

        self.send_header(
            "Content-Type",
            "application/json"
        )

        self.send_header(
            "Content-Length",
            str(len(response))
        )

        self.end_headers()
        self.wfile.write(response)

    def read_json(self):
        length = int(
            self.headers.get("Content-Length", 0)
        )

        if length == 0:
            return {}

        if length > MAX_BODY_BYTES:
            raise ValueError("Request is too large.")

        body = self.rfile.read(length)

        data = json.loads(body.decode("utf-8"))

        if not isinstance(data, dict):
            raise ValueError(
                "Request body must be a JSON object."
            )

        return data

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_GET(self):

        path = urlparse(self.path).path

        if path == "/health":
            self.send_json(get_health())
            return

        super().do_GET()

    def do_POST(self):

        path = urlparse(self.path).path

        try:
            data = self.read_json()

            # ----------------------------------------
            # OLLAMA TEXT GENERATION
            # ----------------------------------------

            if path == "/text":

                prompt = (
                    data.get("prompt")
                    or data.get("message")
                    or ""
                )

                if not prompt.strip():
                    raise ValueError(
                        "Prompt is required."
                    )

                # Forward the website's JSON mode setting to Ollama.
                json_mode = data.get("json_mode", False) is True

                text = generate_ollama_text(
                    prompt,
                    json_mode=json_mode
                )

                self.send_json({
                    "success": True,
                    "text": text,
                    "response": text
                })

                return

            # ----------------------------------------
            # COMFYUI IMAGE GENERATION
            # ----------------------------------------

            if path == "/generate":

                prompt = (
                    data.get("prompt")
                    or data.get("product_prompt")
                    or ""
                )

                width = data.get(
                    "width", DEFAULT_WIDTH
                )

                height = data.get(
                    "height", DEFAULT_HEIGHT
                )

                negative_prompt = data.get(
                    "negative_prompt", ""
                )

                steps = data.get(
                    "steps", DEFAULT_STEPS
                )

                cfg = data.get(
                    "cfg", DEFAULT_CFG
                )

                # Accept an optional reference image.
                reference_image = (
                    data.get("reference_image")
                    or data.get("image")
                    or None
                )

                with generation_lock:

                    result = generate_comfy_image(
                        prompt=prompt,
                        width=width,
                        height=height,
                        negative_prompt=negative_prompt,
                        steps=steps,
                        cfg=cfg,
                        reference_image=reference_image
                    )

                self.send_json(result)

                return

            self.send_json({
                "success": False,
                "error": "Endpoint not found"
            }, 404)

        except Exception as error:

            print("\nERROR:", str(error))

            self.send_json({
                "success": False,
                "error": str(error)
            }, 500)


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    print("\n========================================")
    print("TEXTILE CATALOG GENERATOR BACKEND")
    print("========================================")

    print(f"Backend: http://{HOST}:{PORT}")
    print(f"Ollama: {OLLAMA_URL}")
    print(f"Ollama Model: {OLLAMA_MODEL}")
    print(f"ComfyUI: {COMFYUI_URL}")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Output Folder: {OUTPUT_DIR}")

    print("\nService Status:")
    print(json.dumps(get_health(), indent=4))

    print("\nBackend started successfully.")
    print("Press Ctrl+C to stop.\n")

    server = ThreadingHTTPServer(
        (HOST, PORT),
        CatalogHandler
    )

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        print("\nStopping backend...")

    finally:
        server.server_close()
