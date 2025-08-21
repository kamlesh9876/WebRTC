import os
import socket
import logging
from datetime import datetime
from dotenv import load_dotenv
from flask import Flask, render_template, jsonify, request, send_from_directory, url_for
from flask_cors import CORS
import qrcode
from pathlib import Path
import sys

# Load environment variables
load_dotenv()

# Configuration
BASE_DIR = Path(__file__).parent.absolute()
STATIC_DIR = BASE_DIR / "static"
LOGS_DIR = BASE_DIR / "logs"

# Ensure directories exist
STATIC_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / 'server.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder=str(STATIC_DIR), template_folder="templates")
CORS(app)  # Enable CORS for all routes

# Configuration from environment variables with defaults
app.config.update(
    SECRET_KEY=os.getenv('FLASK_SECRET_KEY', 'dev-secret-key'),
    HOST=os.getenv('HOST', '0.0.0.0'),
    PORT=int(os.getenv('PORT', 5000)),
    DEBUG=os.getenv('FLASK_DEBUG', 'False').lower() == 'true',
    MAX_CONTENT_LENGTH=16 * 1024 * 1024  # 16MB max upload
)

def get_local_ip():
    """Get the local IP address of the machine."""
    try:
        # Try to get a list of all network interfaces
        import socket
        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        
        # If we got a loopback address, try to get a non-loopback address
        if local_ip.startswith('127.'):
            # Try to connect to an external server to determine the local IP
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.settimeout(0.1)
            try:
                # Doesn't need to be reachable
                s.connect(('8.8.8.8', 1))
                local_ip = s.getsockname()[0]
            except Exception:
                # If that fails, try to get all network interfaces
                try:
                    import netifaces
                    for interface in netifaces.interfaces():
                        addrs = netifaces.ifaddresses(interface)
                        if netifaces.AF_INET in addrs:
                            for addr in addrs[netifaces.AF_INET]:
                                ip = addr['addr']
                                if ip != '127.0.0.1' and not ip.startswith('169.254'):
                                    return ip
                except ImportError:
                    pass
                local_ip = '0.0.0.0'  # Bind to all interfaces
            finally:
                s.close()
        return local_ip
    except Exception as e:
        logger.warning(f"Could not determine local IP: {e}")
        return '0.0.0.0'  # Fall back to binding to all interfaces

@app.route('/')
@app.route('/')
def index():
    """Render the main page with QR code for live detection."""
    try:
        # Get the local network IP for the QR code
        network_ip = get_local_ip()
        port = app.config['PORT']
        
        # Generate the URL for the QR code - use the network IP for both dev and prod
        # This ensures the QR code works on mobile devices on the same network
        url = f"http://{network_ip}:{port}/live"
        
        # Log the URL for debugging
        logger.info(f"Generated QR code with URL: {url}")
        
        # Ensure static directory exists
        STATIC_DIR.mkdir(exist_ok=True)
        qr_path = STATIC_DIR / "qr.png"
        
        # Generate QR code
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=10,
            border=4,
        )
        qr.add_data(url)
        qr.make(fit=True)
        
        # Create and save QR code
        img = qr.make_image(fill_color="black", back_color="white")
        img.save(qr_path)
        
        # Get URL for the QR code image
        qr_url = url_for('static', filename='qr.png')
        
        logger.info(f"Generated QR code for URL: {url}")
        return render_template("index.html", qr_url=qr_url, url=url)
    except Exception as e:
        logger.error(f"Error in index route: {e}", exc_info=True)
        return f"An error occurred while generating the QR code: {str(e)}", 500

@app.route('/live')
def live():
    """Render the live detection page."""
    return render_template("live.html")

@app.route('/api/status')
def status():
    """Health check endpoint."""
    return jsonify({
        'status': 'ok',
        'timestamp': datetime.utcnow().isoformat(),
        'version': '1.0.0'
    })

@app.errorhandler(404)
def not_found_error(error):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {error}")
    return jsonify({'error': 'Internal server error'}), 500

@app.route('/static/<path:path>')
def serve_static(path):
    """Serve static files from the static directory."""
    return send_from_directory('static', path)

if __name__ == "__main__":
    try:
        port = int(os.environ.get('PORT', 5000))
        host = os.environ.get('HOST', '0.0.0.0')
        
        logger.info(f"Starting server on {host}:{port}")
        app.run(
            host=host,
            port=port,
            debug=True,  # Enable debug for better error messages
            use_reloader=True
        )
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)
