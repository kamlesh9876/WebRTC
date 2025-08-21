from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
import time

@dataclass
class BoundingBox:
    """Represents a detected object's bounding box."""
    xmin: float  # Normalized [0..1]
    ymin: float  # Normalized [0..1]
    xmax: float  # Normalized [0..1]
    ymax: float  # Normalized [0..1]
    
    @classmethod
    def from_pixel_coords(cls, xmin: int, ymin: int, xmax: int, ymax: int, 
                         img_width: int, img_height: int):
        """Convert from pixel coordinates to normalized coordinates."""
        return cls(
            xmin=xmin / img_width,
            ymin=ymin / img_height,
            xmax=xmax / img_width,
            ymax=ymax / img_height
        )

@dataclass
class Detection:
    """Represents a single object detection."""
    label: str
    score: float
    bbox: BoundingBox

@dataclass
class DetectionResult:
    """Structured detection results for a single frame."""
    frame_id: str  # Can be string or int in JSON
    capture_ts: int  # Timestamp when frame was captured (ms since epoch)
    recv_ts: Optional[int] = None  # Timestamp when frame was received by server
    inference_ts: Optional[int] = None  # Timestamp when inference completed
    detections: List[Dict[str, Any]] = None  # List of detection objects
    
    def __post_init__(self):
        if self.detections is None:
            self.detections = []
    
    def add_detection(self, label: str, score: float, bbox: BoundingBox):
        """Add a new detection to the result."""
        self.detections.append({
            'label': label,
            'score': round(score, 4),  # Round to 4 decimal places
            'xmin': round(bbox.xmin, 4),
            'ymin': round(bbox.ymin, 4),
            'xmax': round(bbox.xmax, 4),
            'ymax': round(bbox.ymax, 4)
        })
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result = asdict(self)
        # Convert timestamps to milliseconds if they're not None
        if result['recv_ts'] is None:
            result['recv_ts'] = int(time.time() * 1000)
        if result['inference_ts'] is None:
            result['inference_ts'] = int(time.time() * 1000)
        return result
