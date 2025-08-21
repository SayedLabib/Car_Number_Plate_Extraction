# Services package
import sys
import os

# Add the car_number_plate_extraction.py directory to path
car_np_path = os.path.join(os.path.dirname(__file__), 'car_number_plate_extraction.py')
if car_np_path not in sys.path:
    sys.path.append(car_np_path)
