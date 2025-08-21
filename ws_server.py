import asyncio
import json
import logging
import signal
import time
import uuid
import numpy as np
from dataclasses import dataclass
from typing import Dict, Set, Optional, List
import cv2
import websockets
from websockets.exceptions import ConnectionClosed
from detection import detect
from detection_models import DetectionResult, BoundingBox

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ws_server.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('ws_server')

# Constants
MAX_FRAME_RATE = 30  # FPS
MIN_FRAME_INTERVAL = 1.0 / MAX_FRAME_RATE
DEFAULT_PORT = 8765

@dataclass
class ClientInfo:
    """Track client connection information."""
    last_frame_time: float = 0.0
    frame_count: int = 0
    connected_at: float = time.time()

def get_local_ip():
    """Get the local IP address of the machine."""
    try:
        # Create a socket connection to an external server to determine the local IP
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.1)
        try:
            # Doesn't need to be reachable
            s.connect(('8.8.8.8', 1))
            local_ip = s.getsockname()[0]
        except Exception:
            local_ip = '127.0.0.1'
        finally:
            s.close()
        return local_ip
    except Exception as e:
        logger.warning(f"Could not determine local IP: {e}")
        return '0.0.0.0'

class WebSocketServer:
    def __init__(self, host: str = None, port: int = DEFAULT_PORT):
        self.host = host or get_local_ip()  # Use local IP if no host specified
        self.port = port
        self.clients: Set[websockets.WebSocketServerProtocol] = set()
        self.client_info: Dict[websockets.WebSocketServerProtocol, ClientInfo] = {}
        self.cap = None
        self.should_stop = False
        self.frame = None
        self.frame_id = 0
        self.frame_lock = asyncio.Lock()
        self.detection_model = detect  # This is the function to call
        self.detection_result: Optional[DetectionResult] = None
        logger.info(f"WebSocket server will listen on: ws://{self.host}:{self.port}")
        
    def _create_detection_result(self, frame_shape) -> DetectionResult:
        """Create a new detection result for the current frame."""
        self.frame_id += 1
        return DetectionResult(
            frame_id=str(self.frame_id),
            capture_ts=int(time.time() * 1000),  # Current time in ms
            recv_ts=None,  # Will be set when broadcasting
            inference_ts=None,  # Will be set after inference
            detections=[]
        )
        
    async def process_detections(self, frame):
        """Process a frame and return detection results."""
        # Create a new detection result for this frame
        height, width = frame.shape[:2]
        detection_result = self._create_detection_result(frame.shape)
        
        try:
            # Run object detection - call the function directly
            boxes, scores, class_ids = self.detection_model(frame)
            
            # Process detections
            for i, (box, score, class_id) in enumerate(zip(boxes, scores, class_ids)):
                x1, y1, x2, y2 = box
                bbox = BoundingBox(
                    xmin=float(x1 / width),
                    ymin=float(y1 / height),
                    xmax=float(x2 / width),
                    ymax=float(y2 / height)
                )
                detection_result.add_detection(
                    label=str(class_id),  # Convert to string for JSON serialization
                    score=float(score),
                    bbox=bbox
                )
                
            # Set inference timestamp
            detection_result.inference_ts = int(time.time() * 1000)
            
            return detection_result
            
        except Exception as e:
            logger.error(f"Error processing detections: {e}", exc_info=True)
            # Return empty detections on error
            detection_result.inference_ts = int(time.time() * 1000)
            return detection_result

    def _init_camera(self):
        """Initialize the camera with error handling."""
        # Try different camera indices
        for i in range(2):  # Try first two camera indices (0 and 1)
            try:
                logger.info(f"Attempting to initialize camera index {i}")
                self.cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # Use DSHOW on Windows
                
                if self.cap.isOpened():
                    # Try to set camera properties
                    try:
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                        self.cap.set(cv2.CAP_PROP_FPS, MAX_FRAME_RATE)
                        logger.info(f"Successfully initialized camera index {i}")
                        return True
                    except Exception as e:
                        logger.warning(f"Could not set all camera properties: {e}")
                        # Continue with default properties if setting fails
                        return True
                
                # If we get here, the camera didn't open successfully
                self.cap.release()
                
            except Exception as e:
                logger.warning(f"Error initializing camera index {i}: {e}")
                if hasattr(self, 'cap') and self.cap is not None:
                    self.cap.release()
        
        # If we get here, no camera was successfully opened
        logger.error("Failed to initialize any camera")
        return False

    async def start(self):
        """Start the WebSocket server and video capture."""
        # Log server start information
        logger.info(f"Starting WebSocket server on ws://{self.host}:{self.port}")
        
        # Initialize video capture with error handling
        if not self._init_camera():
            error_msg = "No camera found. Please ensure a camera is connected and not in use by another application."
            logger.error(error_msg)
            self.dummy_frame = True
            self.frame = self._create_error_frame(error_msg)
            logger.warning("Using dummy frame due to camera initialization error")

        # Set desired camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, MAX_FRAME_RATE)

        # Start the WebSocket server
        async with websockets.serve(self.handler, self.host, self.port, ping_interval=20, ping_timeout=10, close_timeout=5, max_size=2**20):
            logger.info(f"WebSocket server started on ws://{self.host}:{self.port}")
            await self.video_processing_loop()

    def _create_error_frame(self, message: str):
        """Create a frame with an error message."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "Camera Error:", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        y = 150
        for line in [message[i:i+40] for i in range(0, len(message), 40)]:
            cv2.putText(frame, line, (50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
            y += 30
        return frame

    async def video_processing_loop(self):
        """Main loop for processing video frames."""
        last_frame_time = time.time()
        frame_count = 0
        consecutive_errors = 0
        MAX_CONSECUTIVE_ERRORS = 5
        
        while not self.should_stop:
            try:
                # Calculate time since last frame
                current_time = time.time()
                time_since_last = current_time - last_frame_time
                
                # Skip if we're ahead of schedule
                if time_since_last < MIN_FRAME_INTERVAL:
                    await asyncio.sleep(max(0, MIN_FRAME_INTERVAL - time_since_last - 0.001))
                    continue
                
                # Read frame from camera
                if not hasattr(self, 'cap') or self.cap is None or not self.cap.isOpened():
                    logger.warning("Camera not available, attempting to reinitialize...")
                    if not self._init_camera():
                        error_msg = "Failed to reinitialize camera. Please check the camera connection."
                        logger.error(error_msg)
                        self.frame = self._create_error_frame(error_msg)
                        await asyncio.sleep(2)  # Wait before retrying
                        continue
                
                # Capture frame
                ret, frame = self.cap.read()
                if not ret:
                    consecutive_errors += 1
                    if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                        error_msg = f"Failed to read from camera after {consecutive_errors} attempts"
                        logger.error(error_msg)
                        self.frame = self._create_error_frame("Camera read error")
                        # Try to reinitialize the camera
                        if hasattr(self, 'cap') and self.cap is not None:
                            self.cap.release()
                        if not self._init_camera():
                            await asyncio.sleep(2)  # Wait before retrying
                            continue
                    else:
                        logger.warning(f"Failed to read frame from camera (attempt {consecutive_errors}/{MAX_CONSECUTIVE_ERRORS})")
                        await asyncio.sleep(0.1)  # Small delay before retry
                    continue
                
                # Reset error counter on successful frame read
                consecutive_errors = 0
                
                # Update frame count and timing
                frame_count += 1
                last_frame_time = current_time
                
                # Log FPS every 100 frames
                if frame_count % 100 == 0:
                    fps = 100 / (time.time() - (last_frame_time - time_since_last))
                    logger.info(f"Processing frame {frame_count} at {fps:.1f} FPS")
                
                try:
                    # Process frame to get detections in the new format
                    detection_result = await self.process_detections(frame)
                    
                    # Update frame with detections
                    async with self.frame_lock:
                        self.frame = frame
                        self.detection_result = detection_result
                    
                    # Broadcast detections to all clients
                    await self.broadcast_detections()
                    
                except Exception as e:
                    logger.error(f"Error processing frame: {e}", exc_info=True)
                    # Continue with next frame even if processing fails
                
                # Small sleep to prevent 100% CPU usage
                await asyncio.sleep(0.001)
                
            except asyncio.CancelledError:
                logger.info("Video processing loop cancelled")
                break
                
            except Exception as e:
                logger.error(f"Unexpected error in video processing loop: {e}", exc_info=True)
                await asyncio.sleep(1)  # Prevent tight loop on error
    async def handler(self, websocket, path):
        """Handle WebSocket connections with improved error handling."""
        client_ip = websocket.remote_address[0] if hasattr(websocket, 'remote_address') else 'unknown'
        client_id = id(websocket)
        logger.info(f"New WebSocket connection from {client_ip} (ID: {client_id})")
        
        # Add client to tracking
        self.clients.add(websocket)
        self.client_info[websocket] = ClientInfo()
        
        try:
            # Send initial connection acknowledgment
            try:
                await websocket.send(json.dumps({
                    'type': 'connection_ack',
                    'message': 'Connected to WebSocket server',
                    'client_id': client_id,
                    'server_time': time.time()
                }))
            except Exception as e:
                logger.error(f"Error sending initial message to client {client_id}: {e}")
            
            # Main message handling loop
            async for message in websocket:
                try:
                    data = json.loads(message)
                    logger.debug(f"Received from {client_ip} (ID: {client_id}): {data}")
                    
                    # Handle different message types
                    if data.get('type') == 'ping':
                        await websocket.send(json.dumps({
                            'type': 'pong',
                            'timestamp': time.time()
                        }))
                    
                    # Add more message handlers as needed
                    
                except json.JSONDecodeError:
                    logger.warning(f"Received invalid JSON from client {client_id}")
                    await websocket.send(json.dumps({
                        'type': 'error',
                        'message': 'Invalid JSON format'
                    }))
                except Exception as e:
                    logger.error(f"Error processing message from client {client_id}: {e}", exc_info=True)
        
        except ConnectionClosed:
            logger.info(f"Client disconnected: {client_ip}")
        except json.JSONDecodeError:
            logger.warning(f"Invalid JSON from {client_ip}")
        except Exception as e:
            logger.error(f"Error with client {client_ip}: {e}", exc_info=True)
        finally:
            self.clients.discard(websocket)
            self.client_info.pop(websocket, None)
            try:
                await websocket.close()
            except Exception as e:
                logger.warning(f"Error closing WebSocket connection: {e}")

    async def broadcast_detections(self):
        """Broadcast detections to all connected clients using the new format."""
        if not self.clients or not hasattr(self, 'detection_result') or self.detection_result is None:
            return
            
        # Get the latest detection result
        async with self.frame_lock:
            if not hasattr(self, 'detection_result') or self.detection_result is None:
                return
                
            # Create a copy of the detection result for this broadcast
            detection_result = self.detection_result
            
            # Update receive timestamp
            detection_result.recv_ts = int(time.time() * 1000)
            
            # Convert to dictionary for JSON serialization
            message = detection_result.to_dict()
            
            # Add frame data if available
            if hasattr(self, 'frame') and self.frame is not None:
                try:
                    # Convert frame to JPEG
                    _, jpeg = cv2.imencode('.jpg', self.frame)
                    message['frame_data'] = jpeg.tobytes().hex()
                except Exception as e:
                    logger.warning(f"Error encoding frame: {e}")
            
            # Add message type
            message['type'] = 'detection'
            
        # Prepare message for logging (without frame data to keep logs clean)
        log_message = message.copy()
        if 'frame_data' in log_message:
            log_message['frame_data'] = f"<{len(log_message['frame_data'])//2} bytes>"
        logger.debug(f"Broadcasting detection: {json.dumps(log_message, indent=2)}")
        
        # Broadcast to all connected clients
        disconnected = set()
        for client in self.clients:
            try:
                await client.send(json.dumps(message))
                if client in self.client_info:
                    self.client_info[client].frame_count += 1
                    self.client_info[client].last_frame_time = time.time()
            except (ConnectionClosed, ConnectionResetError, websockets.exceptions.ConnectionClosed) as e:
                logger.info(f"Client disconnected: {e}")
                disconnected.add(client)
            except Exception as e:
                logger.error(f"Error sending to client: {e}")
                disconnected.add(client)
        
        # Clean up disconnected clients
        if disconnected:
            for client in disconnected:
                self.clients.discard(client)
                self.client_info.pop(client, None)
            logger.info(f"Cleaned up {len(disconnected)} disconnected clients")

    def stop(self):
        """Stop the server and clean up resources."""
        logger.info("Shutting down WebSocket server...")
        self.should_stop = True
        self.cleanup()

    def cleanup(self):
        """Clean up resources."""
        try:
            # Notify clients that the server is shutting down
            if hasattr(self, 'clients') and self.clients:
                logger.info(f"Notifying {len(self.clients)} clients about server shutdown")
                shutdown_msg = {
                    'type': 'server_shutdown',
                    'message': 'Server is shutting down',
                    'timestamp': time.time()
                }
                
                # Create a new event loop for the synchronous cleanup
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                
                try:
                    # Run the broadcast in the new event loop
                    loop.run_until_complete(self.broadcast_message('server_shutdown', {'message': 'Server is shutting down'}))
                    # Give clients a moment to receive the message
                    loop.run_until_complete(asyncio.sleep(0.5))
                except Exception as e:
                    logger.error(f"Error during client notification: {e}")
                finally:
                    # Close all client connections
                    for client in list(self.clients):
                        try:
                            asyncio.ensure_future(client.close())
                        except Exception as e:
                            logger.warning(f"Error closing client connection: {e}")
                    
                    # Close the event loop
                    try:
                        loop.run_until_complete(loop.shutdown_asyncgens())
                        loop.close()
                    except Exception as e:
                        logger.warning(f"Error closing event loop: {e}")
            
            # Release camera resources
            if hasattr(self, 'cap') and self.cap is not None:
                try:
                    self.cap.release()
                    logger.info("Camera resources released")
                except Exception as e:
                    logger.error(f"Error releasing camera: {e}")
                finally:
                    self.cap = None
            
            # Clear client tracking
            if hasattr(self, 'clients'):
                self.clients.clear()
            if hasattr(self, 'client_info'):
                self.client_info.clear()
                
            logger.info("Cleanup complete")
            
        except Exception as e:
            logger.error(f"Error during cleanup: {e}", exc_info=True)
        finally:
            # Ensure we don't leave any resources hanging
            if hasattr(self, 'cap') and self.cap is not None:
                try:
                    self.cap.release()
                except:
                    pass
                self.cap = None

        for client in list(self.clients):
            asyncio.create_task(client.close())

        self.clients.clear()


def handle_signal(server, signal_name):
    """Handle OS signals for graceful shutdown."""
    def signal_handler(signum=None, frame=None):
        logger.info(f"Received {signal_name}, shutting down...")
        server.stop()
    return signal_handler

async def main():
    server = WebSocketServer()
    if hasattr(signal, 'SIGINT'):
        try:
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, handle_signal(server, sig.name))
        except (NotImplementedError, RuntimeError):
            # Signal handling not available on this platform
            pass
    
    # Start the server
    await server.start()
    
    # Keep the server running
    try:
        while True:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        logger.info("Server shutdown requested")
    finally:
        await server.stop()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Server error: {e}", exc_info=True)
