"""
E-Mualim Advanced AI Analyzer Module with PDF Report Generation
================================================================
Advanced AI-powered analysis of user behavior with:
- Pattern recognition and anomaly detection
- Predictive analytics for future engagement
- Personalized learning style identification
- Advanced statistical modeling
- Behavioral clustering and segmentation
- Professional PDF report generation
"""

import json
import os
import glob
from datetime import datetime, timedelta
import numpy as np
from collections import defaultdict, Counter
import re
from scipy import stats
from scipy.signal import find_peaks
import warnings
warnings.filterwarnings('ignore')

# PDF generation libraries
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, 
    PageBreak, Image, KeepTogether, ListFlowable, ListItem,
    Flowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.pdfgen import canvas
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.platypus.flowables import HRFlowable
from reportlab.graphics.shapes import Drawing, Line, String, Rect
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib.colors import HexColor, PCMYKColor
from reportlab.graphics import renderPDF
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import io
from PIL import Image as PILImage
import base64


class CustomHeader(Flowable):
    """Custom header flowable for the PDF report"""
    
    def __init__(self, username, report_date):
        Flowable.__init__(self)
        self.username = username
        self.report_date = report_date
        self.width = 7*inch
        self.height = 1.5*inch
        
    def draw(self):
        canvas = self.canv
        canvas.setStrokeColor(HexColor('#1E88E5'))
        canvas.setFillColor(HexColor('#1E88E5'))
        
        # Draw header box
        canvas.rect(0, 0, self.width, self.height, fill=True)
        
        # Add title
        canvas.setFillColor(colors.white)
        canvas.setFont('Helvetica-Bold', 24)
        canvas.drawString(30, self.height - 40, "E-MUALIM AI BEHAVIOR ANALYSIS")
        
        # Add subtitle
        canvas.setFont('Helvetica', 12)
        canvas.drawString(30, self.height - 60, f"User: {self.username}")
        canvas.drawString(30, self.height - 80, f"Generated: {self.report_date}")
        
        # Add logo placeholder (you can replace with actual logo)
        canvas.setFillColor(colors.white)
        canvas.circle(self.width - 50, self.height - 40, 30, fill=False, stroke=True)
        canvas.setFont('Helvetica-Bold', 10)
        canvas.drawCentredString(self.width - 50, self.height - 45, "AI")


class ChartGenerator:
    """Generate charts for the PDF report"""
    
    @staticmethod
    def create_engagement_chart(engagements):
        """Create engagement trend line chart"""
        if len(engagements) < 2:
            return None
            
        drawing = Drawing(400, 200)
        
        # Create line plot
        lp = LinePlot()
        lp.x = 50
        lp.y = 50
        lp.height = 125
        lp.width = 300
        
        # Prepare data
        data = [[(i, e) for i, e in enumerate(engagements[:100])]]  # Limit to 100 points for clarity
        lp.data = data
        
        # Style the plot
        lp.lines[0].strokeColor = HexColor('#2196F3')
        lp.lines[0].strokeWidth = 2
        lp.lines[0].symbol = makeMarker('Circle', size=3)
        lp.lines[0].symbol.fillColor = HexColor('#2196F3')
        
        # Configure axes
        lp.xValueAxis.valueMin = 0
        lp.xValueAxis.valueMax = len(engagements[:100]) - 1
        lp.xValueAxis.valueSteps = [i for i in range(0, len(engagements[:100]), 20)]
        lp.xValueAxis.labelTextFormat = '%d'
        lp.xValueAxis.labels.angle = 0
        
        lp.yValueAxis.valueMin = 0
        lp.yValueAxis.valueMax = 1
        lp.yValueAxis.valueSteps = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        lp.yValueAxis.labelTextFormat = '%.1f'
        
        # Add title
        title = String(200, 185, 'Engagement Trend Analysis', fontSize=12, 
                      fillColor=HexColor('#333333'), textAnchor='middle')
        
        drawing.add(lp)
        drawing.add(title)
        
        return drawing
    
    @staticmethod
    def create_learning_style_pie(learning_scores):
        """Create learning style distribution pie chart"""
        drawing = Drawing(300, 200)
        
        pie = Pie()
        pie.x = 100
        pie.y = 50
        pie.width = 100
        pie.height = 100
        
        # Prepare data
        data = list(learning_scores.values())
        labels = list(learning_scores.keys())
        
        pie.data = data
        pie.labels = [f"{label}\n({value})" for label, value in zip(labels, data)]
        
        # Style the pie
        pie.slices.strokeWidth = 0.5
        pie.slices[0].fillColor = HexColor('#4CAF50')
        pie.slices[1].fillColor = HexColor('#2196F3')
        pie.slices[2].fillColor = HexColor('#FF9800')
        pie.slices[3].fillColor = HexColor('#9C27B0')
        
        # Add title
        title = String(150, 185, 'Learning Style Distribution', fontSize=12,
                      fillColor=HexColor('#333333'), textAnchor='middle')
        
        drawing.add(pie)
        drawing.add(title)
        
        return drawing
    
    @staticmethod
    def create_attention_heatmap(attention_scores):
        """Create attention heatmap visualization"""
        if len(attention_scores) < 10:
            return None
            
        # Create matplotlib figure
        fig, ax = plt.subplots(figsize=(8, 2))
        
        # Reshape data for heatmap
        data_reshaped = np.array(attention_scores[:100]).reshape(1, -1)
        
        # Create heatmap
        im = ax.imshow(data_reshaped, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        
        # Configure axes
        ax.set_yticks([])
        ax.set_xlabel('Session Progress', fontsize=10)
        ax.set_title('Attention Focus Heatmap', fontsize=12, fontweight='bold')
        
        # Add colorbar
        plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.1, fraction=0.05)
        
        # Save to bytes
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        
        return buf
    
    @staticmethod
    def create_emotion_distribution(emotion_scores):
        """Create emotion distribution bar chart"""
        drawing = Drawing(350, 200)
        
        # Create bar chart
        bc = VerticalBarChart()
        bc.x = 50
        bc.y = 50
        bc.height = 125
        bc.width = 250
        
        # Categorize emotions
        categories = ['Low (0-0.3)', 'Medium (0.3-0.7)', 'High (0.7-1.0)']
        low_count = sum(1 for e in emotion_scores if e < 0.3)
        med_count = sum(1 for e in emotion_scores if 0.3 <= e < 0.7)
        high_count = sum(1 for e in emotion_scores if e >= 0.7)
        
        data = [[low_count, med_count, high_count]]
        bc.data = data
        bc.categoryAxis.categoryNames = categories
        
        # Style the bars
        bc.bars[0].fillColor = HexColor('#FF5252')  # Red for low
        bc.bars.strokeWidth = 0.5
        
        # Add title
        title = String(175, 185, 'Emotional State Distribution', fontSize=12,
                      fillColor=HexColor('#333333'), textAnchor='middle')
        
        drawing.add(bc)
        drawing.add(title)
        
        return drawing


class AIBehaviorAnalyzer:
    """
    Advanced AI-powered analyzer for comprehensive user behavior analysis.
    Combines multiple data points across sessions to create a unified user profile.
    Now with professional PDF report generation.
    """
    
    def __init__(self, logs_dir="logs", reports_dir="reports"):
        """
        Initialize the advanced AI analyzer.
        
        Args:
            logs_dir: Directory containing user log files
            reports_dir: Directory to save AI analysis reports
        """
        self.logs_dir = logs_dir
        self.reports_dir = reports_dir
        
        # Ensure directories exist
        os.makedirs(self.logs_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)
        os.makedirs(os.path.join(self.reports_dir, 'ai_reports'), exist_ok=True)
        os.makedirs(os.path.join(self.reports_dir, 'pdf_reports'), exist_ok=True)
        
        # Analysis thresholds
        self.engagement_thresholds = {
            'excellent': 0.85,
            'high': 0.70,
            'medium': 0.50,
            'low': 0.30
        }
        
        # Learning style patterns
        self.learning_styles = {
            'visual': {'high_attention': True, 'emotion_variance': 'low'},
            'kinesthetic': {'high_attention': False, 'emotion_variance': 'high'},
            'auditory': {'high_attention': True, 'emotion_variance': 'medium'}
        }
        
        # Initialize PDF styles
        self._init_pdf_styles()
        
        print("✅ Advanced AI Behavior Analyzer with PDF Generation initialized successfully")
    
    def _init_pdf_styles(self):
        """Initialize custom PDF styles"""
        self.styles = getSampleStyleSheet()
        
        # Custom styles
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Title'],
            fontSize=24,
            textColor=HexColor('#1E88E5'),
            spaceAfter=30,
            alignment=TA_CENTER
        ))
        
        self.styles.add(ParagraphStyle(
            name='SectionHeading',
            parent=self.styles['Heading1'],
            fontSize=16,
            textColor=HexColor('#2196F3'),
            spaceAfter=12,
            spaceBefore=12,
            leftIndent=0,
            bulletIndent=0
        ))
        
        self.styles.add(ParagraphStyle(
            name='SubHeading',
            parent=self.styles['Heading2'],
            fontSize=14,
            textColor=HexColor('#424242'),
            spaceAfter=8,
            spaceBefore=8
        ))
        
        self.styles.add(ParagraphStyle(
            name='BodyTextJustified',
            parent=self.styles['BodyText'],
            alignment=TA_JUSTIFY,
            fontSize=11,
            leading=14
        ))
        
        self.styles.add(ParagraphStyle(
            name='Insight',
            parent=self.styles['Normal'],
            fontSize=12,
            textColor=HexColor('#4CAF50'),
            leftIndent=20,
            bulletIndent=10,
            spaceBefore=6,
            spaceAfter=6
        ))
        
        self.styles.add(ParagraphStyle(
            name='Warning',
            parent=self.styles['Normal'],
            fontSize=12,
            textColor=HexColor('#FF5252'),
            leftIndent=20,
            bulletIndent=10,
            spaceBefore=6,
            spaceAfter=6
        ))
        
        self.styles.add(ParagraphStyle(
            name='Recommendation',
            parent=self.styles['Normal'],
            fontSize=11,
            textColor=HexColor('#333333'),
            leftIndent=20,
            bulletIndent=10,
            spaceBefore=4,
            spaceAfter=4,
            backColor=HexColor('#F5F5F5')
        ))
    
    def _extract_username_from_filename(self, filename):
        """
        Extract username from log filename.
        Handles multiple filename patterns.
        """
        patterns = [
            r"engagement_([^_]+)_summary_\d{8}_\d{6}\.log",
            r"([^_]+)_summary_\d{8}_\d{6}\.log"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, filename)
            if match:
                return match.group(1)
        
        return "unknown"
    
    def _load_all_user_sessions(self, username):
        """
        Load and combine ALL sessions for a specific user across all logs.
        This creates a comprehensive user profile from all their historical data.
        """
        all_user_data = []
        
        # Find all log files
        log_pattern = os.path.join(self.logs_dir, "*_summary_*.log")
        log_files = sorted(glob.glob(log_pattern))
        
        print(f"📁 Searching for sessions of user '{username}'...")
        print(f"📁 Found {len(log_files)} total log files")
        
        sessions_found = 0
        
        for log_file in log_files:
            filename = os.path.basename(log_file)
            file_user = self._extract_username_from_filename(filename)
            
            # Only process files for this specific user
            if file_user != username:
                continue
            
            try:
                sessions_found += 1
                print(f"📖 Loading session {sessions_found}: {filename}")
                
                with open(log_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Extract JSON data from log file
                json_match = re.search(r'Detailed Data:\s*(\[.*\])', content, re.DOTALL)
                
                if json_match:
                    json_str = json_match.group(1)
                    # Clean the JSON string
                    json_str = re.sub(r',\s*\n\s*', ', ', json_str)
                    json_data = json.loads(json_str)
                    all_user_data.extend(json_data)
                    print(f"   ✅ Loaded {len(json_data)} data points")
                else:
                    print(f"   ⚠️ No JSON data found")
                    
            except Exception as e:
                print(f"   ❌ Error loading {filename}: {e}")
        
        # Sort all data by timestamp
        all_user_data.sort(key=lambda x: x.get('timestamp', ''))
        
        print(f"✅ Total data points loaded for '{username}': {len(all_user_data)} from {sessions_found} sessions")
        
        return all_user_data
    
    def _calculate_advanced_statistics(self, data_points):
        """Calculate advanced statistical metrics."""
        if not data_points or len(data_points) < 2:
            return {}
        
        arr = np.array(data_points)
        
        stats_dict = {
            'mean': float(np.mean(arr)),
            'median': float(np.median(arr)),
            'std': float(np.std(arr)),
            'variance': float(np.var(arr)),
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
            'range': float(np.max(arr) - np.min(arr)),
            'q1': float(np.percentile(arr, 25)),
            'q3': float(np.percentile(arr, 75)),
            'iqr': float(np.percentile(arr, 75) - np.percentile(arr, 25)),
            'skewness': float(stats.skew(arr)),
            'kurtosis': float(stats.kurtosis(arr))
        }
        
        return stats_dict
    
    def _detect_engagement_patterns(self, user_data):
        """Advanced pattern detection in engagement data."""
        if len(user_data) < 10:
            return {'error': 'Insufficient data for pattern detection'}
        
        engagements = np.array([point['engagement'] for point in user_data])
        
        # Find peaks and valleys
        peaks, peak_properties = find_peaks(engagements, prominence=0.1)
        valleys, valley_properties = find_peaks(-engagements, prominence=0.1)
        
        # Calculate engagement volatility
        volatility = np.std(np.diff(engagements))
        
        # Detect trend using linear regression
        x = np.arange(len(engagements))
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, engagements)
        
        # Classify trend strength
        if abs(slope) > 0.01:
            if slope > 0:
                trend = 'strongly_improving' if abs(slope) > 0.02 else 'improving'
            else:
                trend = 'strongly_declining' if abs(slope) > 0.02 else 'declining'
        else:
            trend = 'stable'
        
        # Identify engagement cycles
        has_cycles = False
        cycle_period = None
        if len(engagements) > 20:
            autocorr = np.correlate(engagements - np.mean(engagements), 
                                   engagements - np.mean(engagements), 
                                   mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            autocorr = autocorr / autocorr[0]
            
            cycle_peaks, _ = find_peaks(autocorr[1:20], height=0.3)
            has_cycles = len(cycle_peaks) > 0
            cycle_period = cycle_peaks[0] + 1 if has_cycles else None
        
        patterns = {
            'trend': trend,
            'trend_strength': abs(slope),
            'trend_significance': 'significant' if p_value < 0.05 else 'not_significant',
            'volatility': float(volatility),
            'volatility_level': 'high' if volatility > 0.15 else 'medium' if volatility > 0.08 else 'low',
            'peak_count': len(peaks),
            'valley_count': len(valleys),
            'avg_peak_height': float(np.mean(engagements[peaks])) if len(peaks) > 0 else None,
            'avg_valley_depth': float(np.mean(engagements[valleys])) if len(valleys) > 0 else None,
            'has_cycles': has_cycles,
            'cycle_period': int(cycle_period) if cycle_period else None,
            'r_squared': float(r_value ** 2)
        }
        
        return patterns
    
    def _identify_learning_style(self, user_data):
        """Identify user's learning style based on behavior patterns."""
        if len(user_data) < 20:
            return {'style': 'insufficient_data', 'confidence': 0}
        
        attention_scores = [point['attention_score'] for point in user_data]
        emotion_scores = [point['emotion_score'] for point in user_data]
        engagements = [point['engagement'] for point in user_data]
        
        # Calculate key indicators
        avg_attention = np.mean(attention_scores)
        attention_variance = np.var(attention_scores)
        emotion_variance = np.var(emotion_scores)
        consistency = 1 - np.std(engagements)
        
        # Scoring system for different learning styles
        visual_score = 0
        auditory_score = 0
        kinesthetic_score = 0
        reading_score = 0
        
        # Visual learners
        if avg_attention > 0.7:
            visual_score += 3
        if emotion_variance < 0.05:
            visual_score += 2
        if consistency > 0.7:
            visual_score += 2
        
        # Auditory learners
        if 0.5 < avg_attention < 0.75:
            auditory_score += 2
        if 0.05 <= emotion_variance <= 0.15:
            auditory_score += 3
        if 0.5 < consistency < 0.75:
            auditory_score += 2
        
        # Kinesthetic learners
        if attention_variance > 0.1:
            kinesthetic_score += 3
        if emotion_variance > 0.15:
            kinesthetic_score += 3
        if consistency < 0.6:
            kinesthetic_score += 2
        
        # Reading/Writing learners
        if avg_attention > 0.75:
            reading_score += 2
        if consistency > 0.75:
            reading_score += 3
        if emotion_variance < 0.03:
            reading_score += 2
        
        scores = {
            'visual': visual_score,
            'auditory': auditory_score,
            'kinesthetic': kinesthetic_score,
            'reading_writing': reading_score
        }
        
        dominant_style = max(scores, key=scores.get)
        max_score = scores[dominant_style]
        total_score = sum(scores.values())
        confidence = (max_score / total_score * 100) if total_score > 0 else 0
        
        return {
            'dominant_style': dominant_style,
            'confidence': round(confidence, 1),
            'scores': scores,
            'indicators': {
                'avg_attention': round(avg_attention, 2),
                'attention_variance': round(attention_variance, 3),
                'emotion_variance': round(emotion_variance, 3),
                'consistency': round(consistency, 2)
            }
        }
    
    def _predict_future_engagement(self, user_data):
        """Predict future engagement trend using time series analysis."""
        if len(user_data) < 30:
            return {'prediction': 'insufficient_data'}
        
        engagements = np.array([point['engagement'] for point in user_data])
        
        # Use last 50 points for prediction
        recent_data = engagements[-50:]
        x = np.arange(len(recent_data))
        
        # Fit polynomial
        coeffs = np.polyfit(x, recent_data, 2)
        poly = np.poly1d(coeffs)
        
        # Predict next 10 time points
        future_x = np.arange(len(recent_data), len(recent_data) + 10)
        predictions = poly(future_x)
        
        # Clip predictions to valid range
        predictions = np.clip(predictions, 0, 1)
        
        # Calculate prediction confidence
        fitted_values = poly(x)
        ss_res = np.sum((recent_data - fitted_values) ** 2)
        ss_tot = np.sum((recent_data - np.mean(recent_data)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Determine trend direction
        if predictions[-1] > predictions[0] + 0.05:
            forecast = 'improving'
        elif predictions[-1] < predictions[0] - 0.05:
            forecast = 'declining'
        else:
            forecast = 'stable'
        
        return {
            'forecast': forecast,
            'predicted_avg_engagement': float(np.mean(predictions)),
            'confidence': round(max(0, min(100, r_squared * 100)), 1),
            'current_trajectory': 'upward' if coeffs[0] > 0 else 'downward' if coeffs[0] < 0 else 'flat',
            'predictions': predictions.tolist()[:5]
        }
    
    def _analyze_attention_focus_zones(self, user_data):
        """Identify optimal focus zones and attention patterns."""
        if len(user_data) < 10:
            return {'error': 'Insufficient data'}
        
        attention_scores = np.array([point['attention_score'] for point in user_data])
        
        # Identify continuous focus periods
        high_focus_threshold = 0.7
        focused_mask = attention_scores >= high_focus_threshold
        
        # Find continuous sequences
        focus_periods = []
        current_period_length = 0
        
        for is_focused in focused_mask:
            if is_focused:
                current_period_length += 1
            else:
                if current_period_length > 0:
                    focus_periods.append(current_period_length)
                current_period_length = 0
        
        if current_period_length > 0:
            focus_periods.append(current_period_length)
        
        # Calculate time-based patterns
        total_points = len(user_data)
        focused_points = np.sum(focused_mask)
        focus_percentage = (focused_points / total_points * 100) if total_points > 0 else 0
        
        return {
            'total_focus_periods': len(focus_periods),
            'avg_focus_duration': float(np.mean(focus_periods)) if focus_periods else 0,
            'max_focus_duration': int(max(focus_periods)) if focus_periods else 0,
            'focus_percentage': round(focus_percentage, 1),
            'attention_consistency': round(float(1 - np.std(attention_scores)), 2),
            'peak_attention_score': float(np.max(attention_scores)),
            'low_attention_count': int(np.sum(attention_scores < 0.3))
        }
    
    def _analyze_emotional_intelligence(self, user_data):
        """Analyze emotional patterns and emotional intelligence indicators."""
        if len(user_data) < 10:
            return {'error': 'Insufficient data'}
        
        emotion_scores = np.array([point['emotion_score'] for point in user_data])
        
        # Calculate emotional stability
        emotion_variance = np.var(emotion_scores)
        stability_score = max(0, 1 - emotion_variance * 2)
        
        # Identify emotional resilience
        low_emotion_indices = np.where(emotion_scores < 0.4)[0]
        recovery_times = []
        
        for idx in low_emotion_indices:
            recovery_window = emotion_scores[idx:min(idx+10, len(emotion_scores))]
            if len(recovery_window) > 1:
                recovery_idx = np.argmax(recovery_window >= 0.6)
                if recovery_idx > 0:
                    recovery_times.append(recovery_idx)
        
        avg_recovery_time = float(np.mean(recovery_times)) if recovery_times else None
        
        # Positive emotion ratio
        positive_emotions = np.sum(emotion_scores >= 0.7)
        positive_ratio = (positive_emotions / len(emotion_scores) * 100)
        
        # Emotional range
        emotional_range = float(np.max(emotion_scores) - np.min(emotion_scores))
        
        return {
            'stability_score': round(stability_score, 2),
            'stability_level': 'high' if stability_score > 0.7 else 'medium' if stability_score > 0.4 else 'low',
            'positive_emotion_ratio': round(positive_ratio, 1),
            'avg_recovery_time': round(avg_recovery_time, 1) if avg_recovery_time else None,
            'emotional_range': round(emotional_range, 2),
            'resilience_rating': 'excellent' if avg_recovery_time and avg_recovery_time < 3 else 'good' if avg_recovery_time and avg_recovery_time < 5 else 'needs_improvement'
        }
    
    def _generate_personalized_recommendations(self, analysis_results):
        """Generate highly personalized recommendations based on all analysis."""
        recommendations = []
        
        # Engagement-based recommendations
        engagement = analysis_results.get('engagement_analysis', {})
        avg_eng = engagement.get('mean', 0)
        
        if avg_eng < 0.5:
            recommendations.append({
                'priority': 'high',
                'category': 'engagement',
                'recommendation': 'Consider breaking study sessions into shorter, focused intervals (Pomodoro technique)',
                'reason': 'Low average engagement detected'
            })
        elif avg_eng < 0.7:
            recommendations.append({
                'priority': 'medium',
                'category': 'engagement',
                'recommendation': 'Incorporate more interactive elements or hands-on activities',
                'reason': 'Moderate engagement - room for improvement'
            })
        
        # Pattern-based recommendations
        patterns = analysis_results.get('pattern_analysis', {})
        if patterns.get('trend') in ['declining', 'strongly_declining']:
            recommendations.append({
                'priority': 'high',
                'category': 'trend',
                'recommendation': 'Schedule regular breaks and vary learning materials to combat declining engagement',
                'reason': f'Engagement showing {patterns.get("trend")} trend'
            })
        
        if patterns.get('volatility_level') == 'high':
            recommendations.append({
                'priority': 'medium',
                'category': 'consistency',
                'recommendation': 'Create a structured study routine and minimize distractions',
                'reason': 'High engagement volatility indicates inconsistent focus'
            })
        
        # Learning style recommendations
        learning_style = analysis_results.get('learning_style', {})
        style = learning_style.get('dominant_style', '')
        
        style_recommendations = {
            'visual': 'Use more diagrams, charts, color-coding, and visual aids in learning materials',
            'auditory': 'Incorporate audio lectures, discussions, and verbal explanations',
            'kinesthetic': 'Include hands-on activities, experiments, and physical movement',
            'reading_writing': 'Provide comprehensive written materials and note-taking opportunities'
        }
        
        if style in style_recommendations:
            recommendations.append({
                'priority': 'high',
                'category': 'learning_style',
                'recommendation': style_recommendations[style],
                'reason': f'Identified {style} learning preference with {learning_style.get("confidence", 0)}% confidence'
            })
        
        # Attention-based recommendations
        attention = analysis_results.get('attention_analysis', {})
        if attention.get('focus_percentage', 0) < 60:
            recommendations.append({
                'priority': 'high',
                'category': 'attention',
                'recommendation': 'Practice mindfulness techniques and minimize environmental distractions',
                'reason': f'Low focus percentage: {attention.get("focus_percentage", 0):.0f}%'
            })
        
        # Emotional recommendations
        emotion = analysis_results.get('emotional_analysis', {})
        if emotion.get('positive_emotion_ratio', 0) < 40:
            recommendations.append({
                'priority': 'medium',
                'category': 'wellbeing',
                'recommendation': 'Consider adding more enjoyable or gamified elements to make learning more engaging',
                'reason': 'Low positive emotion ratio indicates potential stress or disengagement'
            })
        
        # Predictive recommendations
        prediction = analysis_results.get('prediction', {})
        if prediction.get('forecast') == 'declining':
            recommendations.append({
                'priority': 'high',
                'category': 'intervention',
                'recommendation': 'Immediate intervention needed: Consider changing study approach or seeking additional support',
                'reason': 'Predictive model suggests continued decline in engagement'
            })
        
        # Sort by priority
        priority_order = {'high': 0, 'medium': 1, 'low': 2}
        recommendations.sort(key=lambda x: priority_order.get(x['priority'], 3))
        
        return recommendations
    
    def _generate_narrative_insights(self, analysis_results, recommendations):
        """Generate human-readable narrative insights."""
        engagement = analysis_results.get('engagement_analysis', {})
        avg_eng = engagement.get('mean', 0)
        
        # Overall performance assessment
        if avg_eng >= 0.85:
            performance = "Exceptional performance! This user demonstrates outstanding engagement."
        elif avg_eng >= 0.7:
            performance = "Strong performance with high engagement levels."
        elif avg_eng >= 0.5:
            performance = "Moderate performance with room for improvement."
        else:
            performance = "Performance needs attention. Consider intervention strategies."
        
        # Strengths
        strengths = []
        if engagement.get('mean', 0) > 0.7:
            strengths.append("High overall engagement")
        if analysis_results.get('attention_analysis', {}).get('focus_percentage', 0) > 70:
            strengths.append("Excellent focus and attention")
        if analysis_results.get('emotional_analysis', {}).get('positive_emotion_ratio', 0) > 60:
            strengths.append("Positive emotional state during learning")
        if analysis_results.get('pattern_analysis', {}).get('trend') in ['improving', 'strongly_improving']:
            strengths.append("Improving engagement trend")
        
        if not strengths:
            strengths.append("Shows potential for growth")
        
        # Areas for improvement
        areas_for_improvement = []
        if engagement.get('mean', 0) < 0.6:
            areas_for_improvement.append("Overall engagement levels")
        if analysis_results.get('pattern_analysis', {}).get('volatility_level') == 'high':
            areas_for_improvement.append("Consistency and focus stability")
        if analysis_results.get('emotional_analysis', {}).get('stability_level') == 'low':
            areas_for_improvement.append("Emotional regulation during study")
        if analysis_results.get('attention_analysis', {}).get('focus_percentage', 0) < 60:
            areas_for_improvement.append("Sustained attention and focus")
        
        if not areas_for_improvement:
            areas_for_improvement.append("Continue maintaining excellent performance")
        
        return {
            "overview": performance,
            "strengths": strengths,
            "areas_for_improvement": areas_for_improvement,
            "top_priority": recommendations[0]['recommendation'] if recommendations else "Continue current approach"
        }
    
    def _generate_pdf_report(self, report, username):
        """Generate professional PDF report from analysis data"""
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        pdf_filename = f"ai_analysis_{username}_{timestamp}.pdf"
        pdf_filepath = os.path.join(self.reports_dir, 'pdf_reports', pdf_filename)
        
        # Create PDF document
        doc = SimpleDocTemplate(
            pdf_filepath,
            pagesize=letter,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=72
        )
        
        # Build content
        story = []
        
        # Add custom header
        report_date = datetime.now().strftime('%B %d, %Y at %I:%M %p')
        header = CustomHeader(username, report_date)
        story.append(header)
        story.append(Spacer(1, 0.5*inch))
        
        # Executive Summary Section
        story.append(Paragraph("EXECUTIVE SUMMARY", self.styles['SectionHeading']))
        story.append(HRFlowable(width="100%", thickness=1, color=HexColor('#E0E0E0')))
        story.append(Spacer(1, 0.2*inch))
        
        summary = report.get('summary', {})
        insights = report.get('insights', {})
        
        # Overview paragraph
        overview_text = insights.get('overview', 'No overview available')
        story.append(Paragraph(overview_text, self.styles['BodyTextJustified']))
        story.append(Spacer(1, 0.2*inch))
        
        # Key metrics table
        metrics_data = [
            ['Metric', 'Value', 'Status'],
            ['Overall Engagement', f"{summary.get('overall_engagement', 0):.2f}", 
             self._get_engagement_status(summary.get('overall_engagement', 0))],
            ['Engagement Trend', summary.get('engagement_trend', 'Unknown'), 
             self._get_trend_status(summary.get('engagement_trend', 'Unknown'))],
            ['Learning Style', summary.get('learning_style', 'Unknown'), 'Identified'],
            ['Future Forecast', summary.get('future_forecast', 'Unknown'), 
             self._get_forecast_status(summary.get('future_forecast', 'Unknown'))]
        ]
        
        metrics_table = Table(metrics_data, colWidths=[2*inch, 2*inch, 1.5*inch])
        metrics_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#2196F3')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), HexColor('#F5F5F5')),
            ('GRID', (0, 0), (-1, -1), 1, colors.white),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('PADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(metrics_table)
        story.append(Spacer(1, 0.3*inch))
        
        # Strengths and Improvements
        story.append(Paragraph("KEY FINDINGS", self.styles['SectionHeading']))
        story.append(HRFlowable(width="100%", thickness=1, color=HexColor('#E0E0E0')))
        story.append(Spacer(1, 0.1*inch))
        
        # Strengths
        story.append(Paragraph("<b>Strengths:</b>", self.styles['SubHeading']))
        strengths = insights.get('strengths', [])
        for strength in strengths:
            story.append(Paragraph(f"• {strength}", self.styles['Insight']))
        story.append(Spacer(1, 0.2*inch))
        
        # Areas for Improvement
        story.append(Paragraph("<b>Areas for Improvement:</b>", self.styles['SubHeading']))
        improvements = insights.get('areas_for_improvement', [])
        for improvement in improvements:
            story.append(Paragraph(f"• {improvement}", self.styles['Warning']))
        
        # Page break before detailed analysis
        story.append(PageBreak())
        
        # Detailed Analysis Section
        story.append(Paragraph("DETAILED ANALYSIS", self.styles['SectionHeading']))
        story.append(HRFlowable(width="100%", thickness=1, color=HexColor('#E0E0E0')))
        story.append(Spacer(1, 0.2*inch))
        
        # Add engagement chart
        detailed = report.get('detailed_analysis', {})
        engagements = [point['engagement'] for point in self._last_user_data if 'engagement' in point]
        
        if engagements:
            chart_generator = ChartGenerator()
            engagement_chart = chart_generator.create_engagement_chart(engagements)
            if engagement_chart:
                story.append(engagement_chart)
                story.append(Spacer(1, 0.2*inch))
        
        # Pattern Analysis
        patterns = detailed.get('patterns', {})
        if patterns:
            story.append(Paragraph("Engagement Pattern Analysis", self.styles['SubHeading']))
            pattern_data = [
                ['Pattern', 'Value'],
                ['Trend', patterns.get('trend', 'N/A')],
                ['Volatility Level', patterns.get('volatility_level', 'N/A')],
                ['Peak Count', str(patterns.get('peak_count', 0))],
                ['Valley Count', str(patterns.get('valley_count', 0))],
                ['Has Cycles', 'Yes' if patterns.get('has_cycles') else 'No']
            ]
            
            pattern_table = Table(pattern_data, colWidths=[2*inch, 2*inch])
            pattern_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), HexColor('#4CAF50')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 11),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                ('BACKGROUND', (0, 1), (-1, -1), HexColor('#F8F8F8')),
                ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#E0E0E0')),
                ('PADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(pattern_table)
            story.append(Spacer(1, 0.2*inch))
        
        # Learning Style Analysis with pie chart
        learning = detailed.get('learning_style', {})
        if learning and learning.get('scores'):
            story.append(Paragraph("Learning Style Profile", self.styles['SubHeading']))
            
            chart_generator = ChartGenerator()
            learning_chart = chart_generator.create_learning_style_pie(learning.get('scores', {}))
            if learning_chart:
                story.append(learning_chart)
                story.append(Spacer(1, 0.1*inch))
            
            story.append(Paragraph(
                f"<b>Dominant Style:</b> {learning.get('dominant_style', 'Unknown')} "
                f"(Confidence: {learning.get('confidence', 0)}%)",
                self.styles['Normal']
            ))
            story.append(Spacer(1, 0.2*inch))
        
        # Attention Analysis with heatmap
        attention = detailed.get('focus_analysis', {})
        if attention and not attention.get('error'):
            story.append(Paragraph("Attention & Focus Analysis", self.styles['SubHeading']))
            
            # Try to create attention heatmap
            attention_scores = [point['attention_score'] for point in self._last_user_data if 'attention_score' in point]
            if attention_scores:
                chart_generator = ChartGenerator()
                heatmap = chart_generator.create_attention_heatmap(attention_scores)
                if heatmap:
                    img = Image(heatmap, width=6*inch, height=1.5*inch)
                    story.append(img)
                    story.append(Spacer(1, 0.1*inch))
            
            attention_data = [
                ['Metric', 'Value'],
                ['Focus Percentage', f"{attention.get('focus_percentage', 0)}%"],
                ['Average Focus Duration', f"{attention.get('avg_focus_duration', 0):.1f}"],
                ['Maximum Focus Duration', str(attention.get('max_focus_duration', 0))],
                ['Attention Consistency', f"{attention.get('attention_consistency', 0):.2f}"]
            ]
            
            attention_table = Table(attention_data, colWidths=[2.5*inch, 1.5*inch])
            attention_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), HexColor('#FF9800')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 11),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                ('BACKGROUND', (0, 1), (-1, -1), HexColor('#FFF3E0')),
                ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#FFB74D')),
                ('PADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(attention_table)
            story.append(Spacer(1, 0.2*inch))
        
        # Page break before recommendations
        story.append(PageBreak())
        
        # Recommendations Section
        story.append(Paragraph("PERSONALIZED RECOMMENDATIONS", self.styles['SectionHeading']))
        story.append(HRFlowable(width="100%", thickness=1, color=HexColor('#E0E0E0')))
        story.append(Spacer(1, 0.2*inch))
        
        recommendations = report.get('recommendations', [])
        if recommendations:
            # Group recommendations by priority
            high_priority = [r for r in recommendations if r['priority'] == 'high']
            medium_priority = [r for r in recommendations if r['priority'] == 'medium']
            low_priority = [r for r in recommendations if r['priority'] == 'low']
            
            # High Priority
            if high_priority:
                story.append(Paragraph("🔴 <b>High Priority Actions</b>", self.styles['SubHeading']))
                for rec in high_priority:
                    story.append(Paragraph(
                        f"<b>{rec['category'].upper()}:</b> {rec['recommendation']}",
                        self.styles['Recommendation']
                    ))
                    story.append(Paragraph(
                        f"<i>Reason: {rec['reason']}</i>",
                        ParagraphStyle('Italic', parent=self.styles['Normal'], 
                                     fontSize=10, textColor=HexColor('#666666'),
                                     leftIndent=30)
                    ))
                    story.append(Spacer(1, 0.1*inch))
            
            # Medium Priority
            if medium_priority:
                story.append(Paragraph("🟡 <b>Medium Priority Actions</b>", self.styles['SubHeading']))
                for rec in medium_priority:
                    story.append(Paragraph(
                        f"<b>{rec['category'].upper()}:</b> {rec['recommendation']}",
                        self.styles['Recommendation']
                    ))
                    story.append(Paragraph(
                        f"<i>Reason: {rec['reason']}</i>",
                        ParagraphStyle('Italic', parent=self.styles['Normal'], 
                                     fontSize=10, textColor=HexColor('#666666'),
                                     leftIndent=30)
                    ))
                    story.append(Spacer(1, 0.1*inch))
            
            # Low Priority
            if low_priority:
                story.append(Paragraph("🟢 <b>Low Priority Actions</b>", self.styles['SubHeading']))
                for rec in low_priority:
                    story.append(Paragraph(
                        f"<b>{rec['category'].upper()}:</b> {rec['recommendation']}",
                        self.styles['Recommendation']
                    ))
                    story.append(Spacer(1, 0.1*inch))
        
        # Footer
        story.append(Spacer(1, 0.5*inch))
        story.append(HRFlowable(width="100%", thickness=2, color=HexColor('#2196F3')))
        story.append(Spacer(1, 0.1*inch))
        story.append(Paragraph(
            f"<i>This report was automatically generated by E-Mualim AI Behavior Analyzer v3.0</i>",
            ParagraphStyle('Footer', parent=self.styles['Normal'], 
                         fontSize=9, textColor=HexColor('#666666'),
                         alignment=TA_CENTER)
        ))
        story.append(Paragraph(
            f"<i>Report generated on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}</i>",
            ParagraphStyle('Footer', parent=self.styles['Normal'], 
                         fontSize=9, textColor=HexColor('#666666'),
                         alignment=TA_CENTER)
        ))
        
        # Build PDF
        doc.build(story)
        
        return pdf_filepath
    
    def _get_engagement_status(self, value):
        """Get status label for engagement value"""
        if value >= 0.85:
            return "Excellent"
        elif value >= 0.70:
            return "Good"
        elif value >= 0.50:
            return "Moderate"
        else:
            return "Needs Attention"
    
    def _get_trend_status(self, trend):
        """Get status label for trend"""
        if 'improving' in trend:
            return "Positive"
        elif 'declining' in trend:
            return "Negative"
        else:
            return "Stable"
    
    def _get_forecast_status(self, forecast):
        """Get status label for forecast"""
        if forecast == 'improving':
            return "Positive"
        elif forecast == 'declining':
            return "Negative"
        else:
            return "Stable"
    
    def generate_user_report(self, username):
        """
        Generate comprehensive AI analysis report for a specific user.
        Creates both JSON and PDF versions.
        """
        print(f"\n{'='*70}")
        print(f"🤖 Generating AI Analysis Report for User: {username}")
        print(f"{'='*70}\n")
        
        # Load ALL sessions for this user
        user_data = self._load_all_user_sessions(username)
        self._last_user_data = user_data  # Store for chart generation
        
        if not user_data:
            return {
                "error": f"No data found for user: {username}",
                "timestamp": datetime.now().isoformat()
            }
        
        print(f"🔍 Analyzing {len(user_data)} data points...")
        
        # Extract metrics
        engagements = [point['engagement'] for point in user_data]
        attention_scores = [point['attention_score'] for point in user_data]
        emotion_scores = [point['emotion_score'] for point in user_data]
        
        # Perform comprehensive analysis
        print("📊 Running statistical analysis...")
        engagement_stats = self._calculate_advanced_statistics(engagements)
        attention_stats = self._calculate_advanced_statistics(attention_scores)
        emotion_stats = self._calculate_advanced_statistics(emotion_scores)
        
        print("🔬 Detecting engagement patterns...")
        pattern_analysis = self._detect_engagement_patterns(user_data)
        
        print("🎓 Identifying learning style...")
        learning_style = self._identify_learning_style(user_data)
        
        print("🔮 Predicting future trends...")
        prediction = self._predict_future_engagement(user_data)
        
        print("🎯 Analyzing focus zones...")
        attention_analysis = self._analyze_attention_focus_zones(user_data)
        
        print("💭 Analyzing emotional intelligence...")
        emotional_analysis = self._analyze_emotional_intelligence(user_data)
        
        # Compile all results
        analysis_results = {
            'engagement_analysis': engagement_stats,
            'pattern_analysis': pattern_analysis,
            'learning_style': learning_style,
            'prediction': prediction,
            'attention_analysis': attention_analysis,
            'emotional_analysis': emotional_analysis
        }
        
        print("💡 Generating personalized recommendations...")
        recommendations = self._generate_personalized_recommendations(analysis_results)
        
        # Create comprehensive report
        report = {
            "report_info": {
                "username": username,
                "generated_at": datetime.now().isoformat(),
                "data_points_analyzed": len(user_data),
                "analysis_version": "3.0_advanced_pdf"
            },
            "summary": {
                "overall_engagement": round(engagement_stats.get('mean', 0), 2),
                "engagement_trend": pattern_analysis.get('trend', 'unknown'),
                "learning_style": learning_style.get('dominant_style', 'unknown'),
                "future_forecast": prediction.get('forecast', 'unknown')
            },
            "detailed_analysis": {
                "engagement": engagement_stats,
                "attention": attention_stats,
                "emotion": emotion_stats,
                "patterns": pattern_analysis,
                "learning_style": learning_style,
                "prediction": prediction,
                "focus_analysis": attention_analysis,
                "emotional_intelligence": emotional_analysis
            },
            "recommendations": recommendations,
            "insights": self._generate_narrative_insights(analysis_results, recommendations)
        }
        
        # Save JSON report
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        json_filename = f"ai_analysis_{username}_{timestamp}.json"
        json_filepath = os.path.join(self.reports_dir, 'ai_reports', json_filename)
        
        with open(json_filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"💾 JSON Report saved: {json_filepath}")
        
        # Generate PDF report
        print("📄 Generating PDF report...")
        pdf_filepath = self._generate_pdf_report(report, username)
        print(f"📄 PDF Report saved: {pdf_filepath}")
        
        print(f"✅ Analysis complete for {username}!\n")
        
        # Return report with PDF path included
        report['pdf_report_path'] = pdf_filepath
        
        return report


# ======================== MODULE ENTRY POINT ========================
if __name__ == "__main__":
    """
    Standalone mode for testing the AI analyzer.
    """
    print("🚀 Starting E-Mualim Advanced AI Analyzer with PDF Generation")
    print("=" * 70)
    
    analyzer = AIBehaviorAnalyzer()
    
    # Generate report for all users found
    log_files = glob.glob(os.path.join("logs", "*_summary_*.log"))
    
    if not log_files:
        print("❌ No log files found. Please run a monitoring session first.")
    else:
        # Extract unique usernames
        usernames = set()
        for log_file in log_files:
            filename = os.path.basename(log_file)
            username = analyzer._extract_username_from_filename(filename)
            if username != "unknown":
                usernames.add(username)
        
        print(f"Found {len(usernames)} unique users: {', '.join(usernames)}\n")
        
        # Generate report for each user
        for username in usernames:
            try:
                report = analyzer.generate_user_report(username)
                
                # Display summary
                if 'error' not in report:
                    print("\n" + "="*70)
                    print("📊 REPORT SUMMARY")
                    print("="*70)
                    
                    summary = report.get('summary', {})
                    print(f"👤 User: {username}")
                    print(f"📈 Overall Engagement: {summary.get('overall_engagement', 0):.2f}")
                    print(f"📉 Trend: {summary.get('engagement_trend', 'Unknown')}")
                    print(f"🎓 Learning Style: {summary.get('learning_style', 'Unknown')}")
                    print(f"🔮 Forecast: {summary.get('future_forecast', 'Unknown')}")
                    
                    if 'pdf_report_path' in report:
                        print(f"\n✅ PDF Report Generated: {report['pdf_report_path']}")
                    
                    print("="*70 + "\n")
                    
            except Exception as e:
                print(f"❌ Error analyzing {username}: {e}")
                import traceback
                traceback.print_exc()
    
    print("\n👋 AI Analysis completed!")