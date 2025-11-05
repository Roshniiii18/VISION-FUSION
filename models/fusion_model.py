import torch
import torch.nn as nn
import torch.nn.functional as F

class EmergencyFusionDetector(nn.Module):
    """
    Real-time Multi-Modal Fusion for Autonomous Vehicles
    Combines Camera and Radar data for robust object detection in adverse weather
    """
    
    def __init__(self, num_classes=3):
        super().__init__()
        
        # Camera stream (pretrained features)
        self.camera_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((28, 28))
        )
        
        # Radar stream (heatmap processing)
        self.radar_encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((28, 28))
        )
        
        # Attention-based Fusion
        self.attention = nn.Sequential(
            nn.Conv2d(32, 16, 1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )
        
        # Detection Head
        self.detector = nn.Sequential(
            nn.Linear(64*28*28 + 32*28*28, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes * 5)  # 4 bbox + 1 confidence
        )
        
        self.num_classes = num_classes
    
    def forward(self, camera, radar):
        # Extract features
        cam_features = self.camera_encoder(camera)
        radar_features = self.radar_encoder(radar)
        
        # Attention fusion
        attention_weights = self.attention(radar_features)
        enhanced_radar = radar_features * attention_weights
        
        # Flatten and concatenate
        cam_flat = cam_features.view(cam_features.size(0), -1)
        radar_flat = enhanced_radar.view(enhanced_radar.size(0), -1)
        
        fused_features = torch.cat([cam_flat, radar_flat], dim=1)
        
        # Detection output
        output = self.detector(fused_features)
        output = output.view(-1, self.num_classes, 5)
        
        return output

def create_sample_detection():
    """Create sample detection results for demo"""
    return {
        'clear_weather': {
            'camera': {'cars': 3, 'pedestrians': 2, 'confidence': 0.94},
            'fusion': {'cars': 3, 'pedestrians': 2, 'confidence': 0.96}
        },
        'adverse_weather': {
            'camera': {'cars': 1, 'pedestrians': 0, 'confidence': 0.45},
            'fusion': {'cars': 3, 'pedestrians': 2, 'confidence': 0.88}
        }
    }