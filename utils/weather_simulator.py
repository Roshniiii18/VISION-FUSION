import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter

class WeatherSimulator:
    """Simulate adverse weather conditions for autonomous vehicle testing"""
    
    @staticmethod
    def add_fog(image, intensity=0.6):
        """Add fog effect to image"""
        if isinstance(image, torch.Tensor):
            image = image.numpy().transpose(1, 2, 0)
        
        fog = np.ones_like(image) * 200
        foggy = cv2.addWeighted(image, 1-intensity, fog, intensity, 0)
        return foggy
    
    @staticmethod
    def add_rain(image, intensity=0.5):
        """Add rain effect to image"""
        if isinstance(image, torch.Tensor):
            image = image.numpy().transpose(1, 2, 0)
        
        # Create rain streaks
        rain = np.zeros_like(image)
        h, w = image.shape[:2]
        
        for _ in range(int(100 * intensity)):
            x1, y1 = np.random.randint(0, w), 0
            length = np.random.randint(10, 30)
            thickness = np.random.randint(1, 2)
            cv2.line(rain, (x1, y1), (x1, y1+length), (255, 255, 255), thickness)
        
        rainy = cv2.addWeighted(image, 1-intensity, rain, intensity, 0)
        return rainy
    
    @staticmethod
    def add_snow(image, intensity=0.4):
        """Add snow effect to image"""
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image
        
        # Add snow flakes
        snow_mask = np.random.random(img_array.shape[:2])
        snow_mask = snow_mask < (0.01 * intensity)
        
        snowy = img_array.copy()
        snowy[snow_mask] = 255
        
        return snowy
    
    @staticmethod
    def simulate_adverse_weather(image, weather_type="fog", intensity=0.6):
        """Main method to apply weather effects"""
        if weather_type == "fog":
            return WeatherSimulator.add_fog(image, intensity)
        elif weather_type == "rain":
            return WeatherSimulator.add_rain(image, intensity)
        elif weather_type == "snow":
            return WeatherSimulator.add_snow(image, intensity)
        else:
            return image

def generate_radar_data(image_shape, num_objects=5):
    """Generate synthetic radar data"""
    radar = np.zeros(image_shape[:2])
    h, w = image_shape[:2]
    
    for _ in range(num_objects):
        x, y = np.random.randint(50, w-50), np.random.randint(50, h-50)
        radius = np.random.randint(5, 15)
        cv2.circle(radar, (x, y), radius, 1.0, -1)
    
    return radar