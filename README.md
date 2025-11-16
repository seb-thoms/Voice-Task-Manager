You can run entire thing locally on Pi.

Recommended - Enroll user in a separate device.

To do this, first enable SSH tunnel to forward localhost from your device to Pi.
In your device open terminal and run ssh -L 5000:localhost:5000 ubuntu@rubikpi
Keep terminal open

In Pi(or via SSH), run:
source venv/bin/activate - activates the virtual env
python enrollment_server.py - starts local server on Pi.


In your browser access http://localhost:5000. This will get forwarded to Pi and you'll see the web app.