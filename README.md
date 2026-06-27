# 🚗 AI Road Detection System - Web Interface

A full-stack web application for real-time road damage detection and lane detection using YOLOv8 and OpenCV.

## Features

- ✅ **Road Damage Detection** - Detect and highlight road damage in videos using trained YOLO model
- ✅ **Lane Detection** - Real-time lane detection using Canny edge detection and Hough transforms
- ✅ **Web Interface** - Modern, responsive Flask web application
- ✅ **Video Processing** - Process uploaded videos and download results
- ✅ **Drag & Drop Upload** - Easy file upload with drag-and-drop support

## Project Structure

```
AI-Car-with-Real-time-detection-of-Damaged-Road-and-Lane-Detection/
├── app.py                      # Flask backend application
├── best.pt                      # Trained YOLO model weights
├── itemName.txt                 # Class labels
├── requirements.txt             # Python dependencies
├── templates/
│   └── index.html               # Main web interface
├── static/
│   ├── style.css                # Styling
│   └── script.js                # Frontend logic
├── uploads/                     # Uploaded videos (auto-created)
└── output_Detection/            # Processed videos (auto-created)
```

## Installation

### 1. Install Python Dependencies

```bash
cd "C:\Users\tb266\AI-Car-with-Real-time-detection-of-Damaged-Road-and-Lane-Detection"
pip install -r requirements.txt
```

### 2. Ensure Required Files

Make sure you have:
- `best.pt` - Your trained YOLO model
- `itemName.txt` - Contains class names (one per line)
- Video files for testing (optional)

## Running the Application

### Start the Flask Server

```bash
cd "C:\Users\tb266\AI-Car-with-Real-time-detection-of-Damaged-Road-and-Lane-Detection"
python app.py
```

The application will start at `http://localhost:5000`

### Access the Web Interface

1. Open your web browser
2. Navigate to `http://localhost:5000`
3. Choose between:
   - **Road Damage Detection** - Upload a video to detect road damage
   - **Lane Detection** - Upload a video to detect lanes

## Usage

### Road Damage Detection

1. Go to the "Road Damage Detection" tab
2. Click "Select Video" or drag & drop a video file
3. Wait for processing to complete
4. Download the result video with bounding boxes around detected damage

### Lane Detection

1. Go to the "Lane Detection" tab
2. Click "Select Video" or drag & drop a video file
3. Wait for processing to complete
4. Download the result video with detected lane lines highlighted

## API Endpoints

### POST `/api/process-damage`
- Upload video for road damage detection
- Returns: JSON with processed video filename

### POST `/api/process-lanes`
- Upload video for lane detection
- Returns: JSON with processed video filename

### GET `/api/download/<filename>`
- Download processed video
- Parameters: `filename` - Output video filename

## Configuration

Edit `app.py` to modify:
- `UPLOAD_FOLDER` - Where uploaded videos are stored
- `OUTPUT_FOLDER` - Where processed videos are saved
- `MAX_CONTENT_LENGTH` - Maximum file upload size (default: 500MB)
- Flask debug mode and port

## Troubleshooting

### Port Already in Use
If port 5000 is in use, modify `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5001)  # Change port number
```

### Model Not Loading
Ensure `best.pt` is in the application root directory

### Class Names Not Found
Verify `itemName.txt` exists and contains class labels

### Video Processing Slow
- Reduce video resolution
- Increase frame skip interval in `app.py`
- Reduce YOLO confidence threshold

## System Requirements

- **Python**: 3.8 or higher
- **RAM**: 4GB minimum (8GB recommended)
- **Storage**: 1GB for models and dependencies
- **GPU**: Optional (for faster processing with CUDA)

## Performance Tips

1. Use lower resolution videos for faster processing
2. GPU acceleration speeds up YOLO detection significantly
3. Adjust confidence threshold for detection sensitivity

## License

This project uses YOLOv8 by Ultralytics (AGPL-3.0 License)

## Support

For issues or questions, ensure all dependencies are installed correctly and files are in the right locations.
