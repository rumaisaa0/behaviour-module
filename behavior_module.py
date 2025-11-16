"""
E-Mualim Behavior Module
========================
Monitors learner engagement through webcam using:
- MediaPipe for face detection and attention inference
- DeepFace for emotion detection
- Real-time engagement scoring
- 20-minute periodic summaries
"""

import cv2
import mediapipe as mp
import numpy as np
from deepface import DeepFace
import threading
import time
from datetime import datetime
from collections import defaultdict
import json
import os
import getpass

# ======================== CONFIGURATION ========================
SUMMARY_INTERVAL_SECONDS = 30  # 20 minutes (1200 seconds)
EMOTION_DETECTION_INTERVAL = 30  # Detect emotion every 30 frames
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Attention thresholds (based on face detection confidence and position)
ATTENTION_CONFIDENCE_THRESHOLD = 0.7
FACE_CENTER_TOLERANCE = 0.2  # How much the face can deviate from center

# Engagement weights
ATTENTION_WEIGHT = 0.7
EMOTION_WEIGHT = 0.3

# Positive emotions for engagement scoring
POSITIVE_EMOTIONS = ['happy', 'surprise']
NEUTRAL_EMOTIONS = ['neutral']
NEGATIVE_EMOTIONS = ['sad', 'angry', 'fear', 'disgust']


class BehaviorModule:
    """
    Main class for monitoring learner behavior through webcam.
    Tracks attention, emotion, and calculates engagement scores.
    """
    
    def __init__(self, username=None):
        """Initialize the behavior monitoring module."""
        # MediaPipe Face Detection setup
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0,  # 0 for short-range (< 2m), 1 for full-range
            min_detection_confidence=0.5
        )
        
        # Video capture
        self.cap = None
        self.frame_count = 0
        
        # Current state
        self.current_attention = "Not Focused"
        self.current_emotion = "neutral"
        self.current_attention_score = 0.0
        self.current_emotion_score = 0.5
        self.current_engagement = 0.0
        
        # Data storage for 20-minute periods
        self.engagement_data = []  # List of (timestamp, attention_score, emotion_score, engagement)
        self.attention_focused_count = 0
        self.attention_total_count = 0
        self.emotion_counts = defaultdict(int)
        
        # Period tracking
        self.period_start_time = time.time()
        
        # Thread control
        self.running = False
        self.lock = threading.Lock()
        
        # User identification
        self.username = username or getpass.getuser()
        
        # Ensure log and reports directories exist
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.logs_dir = os.path.join(self.base_dir, 'logs')
        self.reports_dir = os.path.join(self.base_dir, 'reports')
        os.makedirs(self.logs_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)
        
        print(f"✅ Behavior Module initialized successfully in {self.base_dir}")
        print(f"👤 Monitoring session for user: {self.username}")
    
    def _calculate_attention_score(self, detection, frame_width, frame_height):
        """
        Calculate attention score based on face detection confidence and position.
        
        Args:
            detection: MediaPipe face detection result
            frame_width: Width of the video frame
            frame_height: Height of the video frame
        
        Returns:
            float: Attention score between 0.0 and 1.0
        """
        if detection is None:
            return 0.0
        
        # Get detection confidence
        confidence = detection.score[0]
        
        # Get bounding box
        bbox = detection.location_data.relative_bounding_box
        face_center_x = bbox.xmin + bbox.width / 2
        face_center_y = bbox.ymin + bbox.height / 2
        
        # Calculate face size (larger face = closer to camera = more engaged)
        face_size = bbox.width * bbox.height
        size_score = min(1.0, face_size / 0.15)  # Normalize to 0-1
        
        # Calculate deviation from frame center (0.5, 0.5)
        deviation_x = abs(face_center_x - 0.5)
        deviation_y = abs(face_center_y - 0.5)
        total_deviation = deviation_x + deviation_y
        
        # Position score (1.0 if centered, decreases with deviation)
        position_score = max(0.0, 1.0 - (total_deviation / FACE_CENTER_TOLERANCE))
        
        # Combined score: confidence (50%), position (30%), size (20%)
        attention_score = (confidence * 0.5 + position_score * 0.3 + size_score * 0.2)
        
        return min(1.0, max(0.0, attention_score))
    
    def _calculate_emotion_score(self, emotion):
        """
        Calculate emotion score based on detected emotion.
        
        Args:
            emotion: Detected emotion string
        
        Returns:
            float: Emotion score between 0.0 and 1.0
        """
        if emotion in POSITIVE_EMOTIONS:
            return 1.0
        elif emotion in NEUTRAL_EMOTIONS:
            return 0.5
        elif emotion in NEGATIVE_EMOTIONS:
            return 0.2
        else:
            return 0.5  # Default for unknown emotions
    
    def _detect_emotion(self, frame):
        """
        Detect emotion using DeepFace.
        
        Args:
            frame: BGR image frame from OpenCV
        
        Returns:
            str: Detected emotion (e.g., 'happy', 'sad', 'neutral')
        """
        try:
            # DeepFace expects RGB, OpenCV provides BGR
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Analyze emotion (enforce_detection=False to handle cases with no face)
            result = DeepFace.analyze(
                rgb_frame,
                actions=['emotion'],
                enforce_detection=False,
                silent=True
            )
            
            # Handle both single face and multiple faces
            if isinstance(result, list):
                result = result[0]
            
            # Get dominant emotion
            emotion = result['dominant_emotion']
            return emotion.lower()
            
        except Exception as e:
            print(f"⚠️ Emotion detection error: {str(e)}")
            return self.current_emotion  # Keep previous emotion on error
    
    def _calculate_engagement(self, attention_score, emotion_score):
        """
        Calculate overall engagement score.
        
        Args:
            attention_score: Attention score (0.0 to 1.0)
            emotion_score: Emotion score (0.0 to 1.0)
        
        Returns:
            float: Engagement score between 0.0 and 1.0
        """
        engagement = (ATTENTION_WEIGHT * attention_score + 
                     EMOTION_WEIGHT * emotion_score)
        return round(engagement, 2)
    
    def _record_data_point(self, attention_score, emotion_score, engagement):
        """
        Record a data point for the current period.
        
        Args:
            attention_score: Current attention score
            emotion_score: Current emotion score
            engagement: Current engagement score
        """
        timestamp = datetime.now().isoformat()
        
        with self.lock:
            self.engagement_data.append({
                'timestamp': timestamp,
                'attention_score': attention_score,
                'emotion_score': emotion_score,
                'engagement': engagement
            })
            
            # Update attention statistics
            self.attention_total_count += 1
            if attention_score >= ATTENTION_CONFIDENCE_THRESHOLD:
                self.attention_focused_count += 1
            
            # Update emotion statistics
            self.emotion_counts[self.current_emotion] += 1
    
    def _generate_summary(self):
        """
        Generate and save a summary of engagement data.
        Saves both text log and JSON report for dashboard.
        """
        with self.lock:
            if len(self.engagement_data) == 0:
                print("⚠️ No engagement data to summarize — creating empty report")
                return
            
            # Calculate statistics
            avg_engagement = np.mean([d['engagement'] for d in self.engagement_data])
            max_engagement = np.max([d['engagement'] for d in self.engagement_data])
            min_engagement = np.min([d['engagement'] for d in self.engagement_data])
            focused_percentage = (self.attention_focused_count / self.attention_total_count * 100) if self.attention_total_count > 0 else 0
            
            # Emotion distribution
            total_emotions = sum(self.emotion_counts.values())
            emotion_distribution = {
                emotion: (count / total_emotions * 100) if total_emotions > 0 else 0
                for emotion, count in self.emotion_counts.items()
            }
            
            # Calculate session duration
            session_duration = time.time() - self.period_start_time
            duration_minutes = int(session_duration // 60)
            duration_seconds = int(session_duration % 60)
            
            # Format timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            file_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Format text summary
            summary = f"\n{'='*60}\n"
            summary += f"[SESSION SUMMARY - {timestamp}]\n"
            summary += f"{'='*60}\n"
            summary += f"👤 User: {self.username}\n"
            summary += f"⏱️  Session Duration: {duration_minutes}m {duration_seconds}s\n"
            summary += f"📊 Average Engagement: {avg_engagement:.2f}\n"
            summary += f"📈 Maximum Engagement: {max_engagement:.2f}\n"
            summary += f"📉 Minimum Engagement: {min_engagement:.2f}\n"
            summary += f"👁️  Focused {focused_percentage:.0f}% of time\n"
            summary += f"😊 Emotion distribution:\n"
            
            for emotion, percentage in sorted(emotion_distribution.items(), key=lambda x: x[1], reverse=True):
                summary += f"   - {emotion}: {percentage:.0f}%\n"
            
            summary += f"📝 Total data points: {len(self.engagement_data)}\n"
            summary += f"{'='*60}\n"
            
            # Print to console
            print(summary)
            
            # Create JSON report for dashboard
            json_report = {
                'session_info': {
                    'username': self.username,
                    'timestamp': timestamp,
                    'duration_seconds': int(session_duration),
                    'duration_formatted': f"{duration_minutes}m {duration_seconds}s"
                },
                'engagement_metrics': {
                    'average': round(avg_engagement, 2),
                    'maximum': round(max_engagement, 2),
                    'minimum': round(min_engagement, 2)
                },
                'attention_metrics': {
                    'focused_percentage': round(focused_percentage, 2),
                    'focused_count': self.attention_focused_count,
                    'total_count': self.attention_total_count
                },
                'emotion_distribution': {
                    emotion: round(percentage, 2) 
                    for emotion, percentage in emotion_distribution.items()
                },
                'data_points': {
                    'total': len(self.engagement_data),
                    'detailed_data': self.engagement_data
                }
            }
            
            # Save text log with username in filename
            log_filename = os.path.join(self.logs_dir, f"{self.username}_summary_{file_timestamp}.log")
            with open(log_filename, 'w', encoding='utf-8') as f:
                f.write(summary)
                f.write("\nDetailed Data:\n")
                f.write(json.dumps(self.engagement_data, indent=2))
            
            # Save JSON report with username in filename
            #report_filename = os.path.join(self.reports_dir, f"session_report_{self.username}_{file_timestamp}.json")
            #with open(report_filename, 'w', encoding='utf-8') as f:
             #   json.dump(json_report, f, indent=2)
            
            print(f"💾 Log saved: {log_filename}")
            #print(f"📄 Report saved: {report_filename}")
            self._reset_period()
    
    def _reset_period(self):
        """Reset all counters for a new 20-minute period."""
        self.engagement_data = []
        self.attention_focused_count = 0
        self.attention_total_count = 0
        self.emotion_counts = defaultdict(int)
        self.period_start_time = time.time()
        print(f"\n🔄 New monitoring period started at {datetime.now().strftime('%H:%M:%S')}\n")
    
    def _check_summary_trigger(self):
        """Check if it's time to generate a summary."""
        elapsed = time.time() - self.period_start_time
        if elapsed >= SUMMARY_INTERVAL_SECONDS:
            print(f"\n⏰ 20-minute period completed!")
            self._generate_summary()
    
    def start_monitoring(self):
        """Start the webcam monitoring loop."""
        self.running = True
        
        # Initialize camera
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        
        if not self.cap.isOpened():
            print("❌ Error: Could not open webcam")
            self.running = False
            return
        
        print(f"🎥 Webcam monitoring started for user: {self.username}")
        print(f"⏱️  Summary interval: {SUMMARY_INTERVAL_SECONDS/60:.0f} minutes")
        print(f"Press 'q' to quit\n")
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Error: Could not read frame")
                break
            
            self.frame_count += 1
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # ============ ATTENTION DETECTION (every frame) ============
            results = self.face_detection.process(frame_rgb)
            
            if results.detections:
                detection = results.detections[0]  # Use first detected face
                
                # Calculate attention score
                self.current_attention_score = self._calculate_attention_score(
                    detection, frame.shape[1], frame.shape[0]
                )
                
                # Determine attention status
                if self.current_attention_score >= ATTENTION_CONFIDENCE_THRESHOLD:
                    self.current_attention = "Focused"
                else:
                    self.current_attention = "Not Focused"
                
                # Draw face detection
                self.mp_drawing.draw_detection(frame, detection)
                
            else:
                # No face detected
                self.current_attention = "Not Focused"
                self.current_attention_score = 0.0
            
            # ============ EMOTION DETECTION (every N frames) ============
            if self.frame_count % EMOTION_DETECTION_INTERVAL == 0:
                self.current_emotion = self._detect_emotion(frame)
                self.current_emotion_score = self._calculate_emotion_score(self.current_emotion)
            
            # ============ ENGAGEMENT CALCULATION ============
            self.current_engagement = self._calculate_engagement(
                self.current_attention_score,
                self.current_emotion_score
            )
            
            # Record data point
            self._record_data_point(
                self.current_attention_score,
                self.current_emotion_score,
                self.current_engagement
            )
            
            # ============ DISPLAY OVERLAY ============
            # Username display
            cv2.putText(frame, f"User: {self.username}", 
                       (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Attention
            attention_color = (0, 255, 0) if self.current_attention == "Focused" else (0, 0, 255)
            cv2.putText(frame, f"Attention: {self.current_attention}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, attention_color, 2)
            
            # Emotion
            cv2.putText(frame, f"Emotion: {self.current_emotion}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
            
            # Engagement score
            engagement_color = (0, 255, 0) if self.current_engagement >= 0.7 else (0, 165, 255) if self.current_engagement >= 0.4 else (0, 0, 255)
            cv2.putText(frame, f"Engagement: {self.current_engagement:.2f}", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, engagement_color, 2)
            
            # Progress bar for engagement
            bar_width = int(self.current_engagement * 300)
            cv2.rectangle(frame, (10, 100), (10 + bar_width, 120), engagement_color, -1)
            cv2.rectangle(frame, (10, 100), (310, 120), (255, 255, 255), 2)
            
            # Time until next summary
            elapsed = time.time() - self.period_start_time
            remaining = SUMMARY_INTERVAL_SECONDS - elapsed
            minutes_remaining = int(remaining // 60)
            seconds_remaining = int(remaining % 60)
            cv2.putText(frame, f"Next summary: {minutes_remaining:02d}:{seconds_remaining:02d}", 
                       (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Display frame
            cv2.imshow('E-Mualim - Behavior Monitoring', frame)
            
            # ============ CHECK SUMMARY TRIGGER ============
            self._check_summary_trigger()
            
            # Check for quit key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n👋 Quitting...")
                break
        
        # Cleanup
        self.stop_monitoring()
    
    def stop_monitoring(self):
        """Stop monitoring and cleanup resources."""
        self.running = False
        
        # Generate final summary before closing
        print("\n🛑 Stopping monitoring...")
        if len(self.engagement_data) > 0:
            print("📊 Generating final session summary...")
            self._generate_summary()
        
        # Release camera
        if self.cap is not None:
            self.cap.release()
            print("📷 Camera released")
        
        # Close all windows
        cv2.destroyAllWindows()
        
    # Close MediaPipe only if it's properly initialized and has the close method
        try:
            if (hasattr(self, 'face_detection') and 
                self.face_detection is not None and 
                hasattr(self.face_detection, 'close')):
                self.face_detection.close()
                print("🔍 MediaPipe resources released")
        except Exception as e:
            print(f"⚠️ Error closing MediaPipe: {e}")
        
        print("✅ Monitoring stopped, all resources released")
        
    def get_current_behavior(self):
        """
        Get current behavior data in JSON format.
        
        Returns:
            dict: Current behavior data
        """
        with self.lock:
            return {
                'username': self.username,
                'timestamp': datetime.now().isoformat(),
                'attention': self.current_attention,
                'attention_score': round(self.current_attention_score, 2),
                'emotion': self.current_emotion,
                'emotion_score': round(self.current_emotion_score, 2),
                'engagement': self.current_engagement,
                'period_data_points': len(self.engagement_data),
                'time_until_summary': int(SUMMARY_INTERVAL_SECONDS - (time.time() - self.period_start_time))
            }


# ======================== MODULE ENTRY POINT ========================
if __name__ == "__main__":
    """
    Standalone mode for testing the behavior module.
    """
    print("🚀 Starting E-Mualim Behavior Module (Standalone Mode)")
    print("=" * 60)
    
    # Get username for this session
    username = input("Enter username (press Enter for current system user): ").strip()
    if not username:
        username = getpass.getuser()
    
    module = BehaviorModule(username=username)
    
    try:
        module.start_monitoring()
    except KeyboardInterrupt:
        print("\n\n⚠️ Keyboard interrupt received")
    finally:
        module.stop_monitoring()
        print("\n👋 Goodbye!")