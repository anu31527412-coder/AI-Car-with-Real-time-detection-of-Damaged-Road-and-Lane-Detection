#!/bin/bash
# Quick Start Setup Script for AI Road Detection System

echo "================================================"
echo "  AI Road Detection System - Quick Setup"
echo "================================================"
echo ""

# Check Python installation
echo "✓ Checking Python installation..."
python --version
if [ $? -ne 0 ]; then
    echo "✗ Python is not installed or not in PATH"
    exit 1
fi

echo ""
echo "✓ Checking pip installation..."
pip --version
if [ $? -ne 0 ]; then
    echo "✗ pip is not installed"
    exit 1
fi

echo ""
echo "✓ Installing Python dependencies..."
echo "  This may take a few minutes..."
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "✗ Failed to install dependencies"
    exit 1
fi

echo ""
echo "✓ All dependencies installed successfully!"
echo ""
echo "================================================"
echo "  Next Steps:"
echo "================================================"
echo ""
echo "1. Ensure MySQL Server is running:"
echo "   - Windows: Services → MySQL80 should be running"
echo "   - Linux:   sudo systemctl status mysql"
echo "   - macOS:   brew services list | grep mysql"
echo ""
echo "2. Update MySQL credentials in app.py (lines 26-30):"
echo "   MYSQL_HOST = 'localhost'"
echo "   MYSQL_USER = 'root'"
echo "   MYSQL_PASSWORD = ''  # Your password here"
echo "   MYSQL_DATABASE = 'road_detection_system'"
echo ""
echo "3. Start the application:"
echo "   python app.py"
echo ""
echo "4. Open in browser:"
echo "   http://localhost:5000"
echo ""
echo "5. Create a new account and start using the system!"
echo ""
echo "================================================"
