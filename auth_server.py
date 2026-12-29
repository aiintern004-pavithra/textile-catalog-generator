
import os
import json
import time
import hmac
import hashlib
import secrets
import threading
import urllib.parse
import urllib.request

from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http.cookies import SimpleCookie


# ============================================================
# CONFIGURATION
# ============================================================

HOST = "127.0.0.1"
PORT = 8003

BASE_DIR = Path(__file__).resolve().parent
USERS_FILE = BASE_DIR / "users.json"

FRONTEND_ORIGIN = "http://127.0.0.1:5500"
CATALOG_URL = "http://127.0.0.1:5500/frontend/index.html"

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
GOOGLE_REDIRECT_URI = "http://127.0.0.1:8003/auth/google/callback"

SESSION_DURATION = 60 * 60 * 24 * 7

sessions = {}
pending_google = {}

lock = threading.RLock()


# ============================================================
# JSON STORAGE
# ============================================================

def load_users():
    if not USERS_FILE.exists():
        USERS_FILE.write_text("{}", encoding="utf-8")

    try:
        return json.loads(USERS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def save_users(users):
    temporary = USERS_FILE.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(users, indent=4),
        encoding="utf-8"
    )

    os.replace(temporary, USERS_FILE)


# ============================================================
# PASSWORD SECURITY
# ============================================================

def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)

    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        310000
    )

    return {
        "salt": salt,
        "password_hash": hashed.hex()
    }


def verify_password(password, account):
    try:
        result = hash_password(password, account["salt"])
        return hmac.compare_digest(
            result["password_hash"],
            account["password_hash"]
        )
    except (KeyError, ValueError):
        return False


# ============================================================
# SESSION MANAGEMENT
# ============================================================

def create_session(username):
    token = secrets.token_urlsafe(32)

    sessions[token] = {
        "username": username,
        "expires": time.time() + SESSION_DURATION
    }

    return token


def get_session(handler):
    cookie = SimpleCookie()

    try:
        cookie.load(handler.headers.get("Cookie", ""))
        token = cookie["catalog_session"].value
    except (KeyError, Exception):
        return None

    session = sessions.get(token)

    if not session:
        return None

    if session["expires"] < time.time():
        sessions.pop(token, None)
        return None

    return session


# ============================================================
# HTTP SERVER
# ============================================================

class AuthHandler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):
        print("[AUTH]", format % args)

    def send_json(self, status, data, cookie=None, clear_cookie=False):

        body = json.dumps(data).encode("utf-8")

        self.send_response(status)

        self.send_header(
            "Content-Type",
            "application/json; charset=utf-8"
        )

        self.send_header(
            "Access-Control-Allow-Origin",
            FRONTEND_ORIGIN
        )

        self.send_header(
            "Access-Control-Allow-Credentials",
            "true"
        )

        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type"
        )

        self.send_header(
            "Access-Control-Allow-Methods",
            "GET, POST, OPTIONS"
        )

        self.send_header("Cache-Control", "no-store")

        if cookie:
            self.send_header(
                "Set-Cookie",
                f"catalog_session={cookie}; HttpOnly; Path=/; "
                f"SameSite=Lax; Max-Age={SESSION_DURATION}"
            )

        if clear_cookie:
            self.send_header(
                "Set-Cookie",
                "catalog_session=; HttpOnly; Path=/; "
                "SameSite=Lax; Max-Age=0"
            )

        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_redirect(self, location):
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def read_body(self):

        length = int(self.headers.get("Content-Length", 0))

        if length > 10000:
            raise ValueError("Request is too large.")

        raw = self.rfile.read(length)

        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self):

        self.send_response(204)

        self.send_header(
            "Access-Control-Allow-Origin",
            FRONTEND_ORIGIN
        )

        self.send_header(
            "Access-Control-Allow-Credentials",
            "true"
        )

        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type"
        )

        self.send_header(
            "Access-Control-Allow-Methods",
            "GET, POST, OPTIONS"
        )

        self.end_headers()

    # --------------------------------------------------------
    # GET REQUESTS
    # --------------------------------------------------------

    def do_GET(self):

        if self.path == "/health":
            self.send_json(200, {
                "success": True,
                "service": "authentication",
                "status": "online"
            })
            return

        if self.path == "/auth/google":
            self.google_login()
            return

        if self.path == "/auth/google/callback":
            self.google_callback()
            return

        if self.path == "/auth/session":

            session = get_session(self)

            if not session:
                self.send_json(401, {
                    "success": False,
                    "error": "Not authenticated."
                })
                return

            self.send_json(200, {
                "success": True,
                "username": session["username"]
            })
            return

        self.send_json(404, {
            "success": False,
            "error": "Endpoint not found."
        })

    # --------------------------------------------------------
    # POST REQUESTS
    # --------------------------------------------------------

    def do_POST(self):

        try:
            data = self.read_body()

            if self.path == "/auth/signup":
                self.signup(data)

            elif self.path == "/auth/signin":
                self.signin(data)

            elif self.path == "/auth/login":
                self.username_login(data)

            elif self.path == "/auth/logout":
                self.logout()

            else:
                self.send_json(404, {
                    "success": False,
                    "error": "Endpoint not found."
                })

        except (ValueError, json.JSONDecodeError) as error:
            self.send_json(400, {
                "success": False,
                "error": str(error)
            })

        except Exception as error:
            print("[AUTH ERROR]", error)

            self.send_json(500, {
                "success": False,
                "error": "Internal authentication server error."
            })

    # --------------------------------------------------------
    # SIGN UP
    # --------------------------------------------------------

    def signup(self, data):

        username = data.get("username", "").strip()
        email = data.get("email", "").strip().lower()
        password = data.get("password", "")

        if not username or not email or not password:
            raise ValueError("All fields are required.")

        if len(username) < 3 or len(username) > 40:
            raise ValueError("Username must contain 3 to 40 characters.")

        if not all(c.isalnum() or c in "_-" for c in username):
            raise ValueError("Username can contain letters, numbers, _ and -.")

        if len(email) > 254 or "@" not in email:
            raise ValueError("Enter a valid email address.")

        if len(password) < 8 or len(password) > 128:
            raise ValueError("Password must contain 8 to 128 characters.")

        with lock:
            users = load_users()

            for account in users.values():

                if account["username"].lower() == username.lower():
                    self.send_json(409, {
                        "success": False,
                        "error": "Username already exists."
                    })
                    return

                if account["email"].lower() == email:
                    self.send_json(409, {
                        "success": False,
                        "error": "Email already registered."
                    })
                    return

            hashed = hash_password(password)

            users[secrets.token_hex(16)] = {
                "username": username,
                "email": email,
                "salt": hashed["salt"],
                "password_hash": hashed["password_hash"],
                "provider": "local",
                "created_at": time.time()
            }

            save_users(users)

        self.send_json(201, {
            "success": True,
            "message": "Account created. Please log in with your username."
        })

    # --------------------------------------------------------
    # EMAIL SIGN IN
    # --------------------------------------------------------

    def signin(self, data):

        email = data.get("email", "").strip().lower()
        password = data.get("password", "")

        with lock:
            users = load_users()

            account = next(
                (
                    user for user in users.values()
                    if user["email"].lower() == email
                ),
                None
            )

            if not account or not verify_password(password, account):
                self.send_json(401, {
                    "success": False,
                    "error": "Incorrect email or password."
                })
                return

        self.send_json(200, {
            "success": True,
            "message": "Email verified. Continue to username login."
        })

    # --------------------------------------------------------
    # USERNAME LOGIN
    # --------------------------------------------------------

    def username_login(self, data):

        username = data.get("username", "").strip()
        password = data.get("password", "")

        with lock:
            users = load_users()

            account = next(
                (
                    user for user in users.values()
                    if user["username"].lower() == username.lower()
                ),
                None
            )

            if not account or not verify_password(password, account):
                self.send_json(401, {
                    "success": False,
                    "error": "Incorrect username or password."
                })
                return

            token = create_session(account["username"])

        self.send_json(
            200,
            {
                "success": True,
                "message": "Login successful.",
                "username": account["username"]
            },
            cookie=token
        )

    # --------------------------------------------------------
    # GOOGLE OAUTH
    # --------------------------------------------------------

    def google_login(self):

        if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
            self.send_redirect(
                FRONTEND_ORIGIN +
                "/authentication.html?google=not_configured"
            )
            return

        state = secrets.token_urlsafe(32)
        pending_google[state] = time.time()

        params = {
            "client_id": GOOGLE_CLIENT_ID,
            "redirect_uri": GOOGLE_REDIRECT_URI,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state
        }

        url = (
            "https://accounts.google.com/o/oauth2/v2/auth?"
            + urllib.parse.urlencode(params)
        )

        self.send_redirect(url)

    def google_callback(self):

        query = urllib.parse.parse_qs(
            urllib.parse.urlparse(self.path).query
        )

        state = query.get("state", [""])[0]
        code = query.get("code", [""])[0]

        if not state or state not in pending_google:
            self.send_redirect(
                FRONTEND_ORIGIN + "/authentication.html?google=failed"
            )
            return

        if time.time() - pending_google.pop(state) > 600:
            self.send_redirect(
                FRONTEND_ORIGIN + "/authentication.html?google=expired"
            )
            return

        if not code:
            self.send_redirect(
                FRONTEND_ORIGIN + "/authentication.html?google=failed"
            )
            return

        try:
            token_request = urllib.request.Request(
                "https://oauth2.googleapis.com/token",
                data=urllib.parse.urlencode({
                    "code": code,
                    "client_id": GOOGLE_CLIENT_ID,
                    "client_secret": GOOGLE_CLIENT_SECRET,
                    "redirect_uri": GOOGLE_REDIRECT_URI,
                    "grant_type": "authorization_code"
                }).encode(),
                headers={
                    "Content-Type": "application/x-www-form-urlencoded"
                }
            )

            with urllib.request.urlopen(token_request, timeout=20) as response:
                token_data = json.loads(response.read())

            access_token = token_data["access_token"]

            profile_request = urllib.request.Request(
                "https://openidconnect.googleapis.com/v1/userinfo",
                headers={
                    "Authorization": "Bearer " + access_token
                }
            )

            with urllib.request.urlopen(profile_request, timeout=20) as response:
                profile = json.loads(response.read())

            if not profile.get("email_verified"):
                raise ValueError("Google email is not verified.")

            email = profile["email"].lower()

            with lock:
                users = load_users()

                account = next(
                    (
                        user for user in users.values()
                        if user["email"].lower() == email
                    ),
                    None
                )

                if account is None:

                    base = email.split("@")[0]
                    username = base[:30]
                    existing = {
                        user["username"].lower()
                        for user in users.values()
                    }

                    candidate = username
                    number = 1

                    while candidate.lower() in existing:
                        candidate = f"{username[:30]}{number}"
                        number += 1

                    account = {
                        "username": candidate,
                        "email": email,
                        "salt": "",
                        "password_hash": "",
                        "provider": "google",
                        "created_at": time.time()
                    }

                    users[secrets.token_hex(16)] = account
                    save_users(users)

            # Google authentication is the first factor.
            # The user must still set a local password before
            # using the separate username/password login page.
            self.send_redirect(
                FRONTEND_ORIGIN +
                "/authentication.html?google=success&username="
                + urllib.parse.quote(account["username"])
            )

        except Exception as error:
            print("[GOOGLE ERROR]", error)

            self.send_redirect(
                FRONTEND_ORIGIN + "/authentication.html?google=failed"
            )

    # --------------------------------------------------------
    # LOGOUT
    # --------------------------------------------------------

    def logout(self):

        session = get_session(self)

        if session:
            cookie = SimpleCookie()
            cookie.load(self.headers.get("Cookie", ""))
            token = cookie["catalog_session"].value
            sessions.pop(token, None)

        self.send_json(
            200,
            {"success": True, "message": "Logged out."},
            clear_cookie=True
        )


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    USERS_FILE.touch(exist_ok=True)

    print("=" * 55)
    print("TEXTILE AI CATALOG STUDIO - AUTHENTICATION SERVER")
    print("=" * 55)
    print("Authentication URL: http://127.0.0.1:8003")
    print("JSON Database:", USERS_FILE)
    print("Google OAuth:", bool(GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET))
    print("=" * 55)

    server = ThreadingHTTPServer((HOST, PORT), AuthHandler)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nAuthentication server stopped.")
        server.server_close()
