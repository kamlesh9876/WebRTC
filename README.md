# Real-Time Object Detection with YOLO and WebRTC

A real-time object detection application that uses YOLO (You Only Look Once) for object detection and WebRTC for streaming video and detection results to web clients.

## Features

- 🚀 Real-time object detection using YOLO model
- 🌐 Web-based interface accessible from any device
- 📱 Mobile-friendly responsive design with QR code access
- 📊 Real-time detection statistics and analytics
- 📸 Capture and save detection snapshots
- 🔄 WebSocket-based communication for low-latency updates
- 🐳 Docker support for easy deployment
- 📊 Performance benchmarking tools

## Prerequisites

- Docker and Docker Compose (recommended)
- or Python 3.7+ with pip
- Modern web browser (Chrome, Firefox, Edge, or Safari)

## Quick Start

1. Clone the repository:
   ```bash
   git clone https://github.com/kamlesh9876/WebRTC.git
   cd WebRTC
   ```

2. Start the application using Docker (recommended):
   ```bash
   docker-compose up --build
   ```
   Or using the start script:
   ```bash
   # For CPU/WebAssembly mode (default)
   ./start.sh
   
   # For GPU acceleration (requires NVIDIA Docker)
   ./start.sh --gpu
   ```

3. Open your browser and navigate to:
   ```
   http://localhost:3000
   ```
   
4. Scan the displayed QR code with your phone's camera
5. Allow camera access when prompted on your phone
6. You should now see your phone's camera feed with object detection overlays on your laptop

### For Direct Network Access Issues

If your phone cannot connect directly to your laptop:
```bash
# Start with ngrok for public URL
./start.sh --ngrok
```
Then copy the ngrok URL shown in the terminal to your phone's browser.

## Configuration

Copy the `.env.example` file to `.env` and update the configuration as needed:

```bash
cp .env.example .env
```

## Performance Benchmarking

To collect performance metrics:
```bash
./bench/run_bench.sh --duration 30 --mode wasm
# or for GPU mode
./bench/run_bench.sh --duration 30 --mode gpu
```

View the results in `bench/metrics.json`

## Project Structure

```
WebRTC/
├── .env                    # Environment variables
├── docker-compose.yml      # Docker Compose configuration
├── start.sh                # Startup script with various modes
├── bench/                  # Benchmarking tools
│   └── run_bench.sh        # Benchmark runner
├── server/                 # Backend server code
│   ├── server.py           # Flask web server
│   └── ws_server.py        # WebSocket server
├── detection/              # Object detection logic
│   ├── detection.py        # Detection implementation
│   └── models/             # Model files
├── static/                 # Frontend assets
│   ├── css/                # Stylesheets
│   ├── js/                 # JavaScript files
│   └── qr.png              # Generated QR code
└── templates/              # HTML templates
    ├── index.html          # Landing page
    └── live.html           # Live detection page
```

## API Endpoints

- `GET /`: Main page with QR code
- `GET /live`: Live object detection page
- `GET /api/status`: Health check endpoint
- `WS ws://host:8765`: WebSocket endpoint for real-time updates

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `HOST` | Server host | `0.0.0.0` |
| `PORT` | Server port | `5000` |
| `FLASK_DEBUG` | Enable debug mode | `False` |
| `FLASK_SECRET_KEY` | Secret key for session management | `your-secret-key-here` |
| `WS_HOST` | WebSocket host | `0.0.0.0` |
| `WS_PORT` | WebSocket port | `8765` |
| `MODEL_PATH` | Path to YOLO ONNX model | `./models/yolov5n.onnx` |
| `CLASS_NAMES_PATH` | Path to class names file | `./models/coco.names` |
| `CONFIDENCE_THRESHOLD` | Minimum confidence threshold | `0.4` |
| `NMS_THRESHOLD` | Non-maximum suppression threshold | `0.45` |
| `MAX_FRAME_RATE` | Maximum frames per second | `30` |
| `MAX_DETECTIONS` | Maximum number of detections per frame | `100` |
| `LOG_LEVEL` | Logging level | `INFO` |
| `LOG_FILE` | Path to log file | `logs/application.log` |

## Troubleshooting

- **Camera not working**: Ensure the camera is properly connected and you've granted camera permissions in your browser.
- **Model not found**: Verify that the YOLO model and class names files exist in the `models` directory.
- **WebSocket connection issues**: Make sure the WebSocket server is running and accessible from the client.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- YOLO: [https://pjreddie.com/darknet/yolo/](https://pjreddie.com/darknet/yolo/)
- ONNX Runtime: [https://onnxruntime.ai/](https://onnxruntime.ai/)
- Flask: [https://flask.palletsprojects.com/](https://flask.palletsprojects.com/)
- WebSockets: [https://websockets.readthedocs.io/](https://websockets.readthedocs.io/)
