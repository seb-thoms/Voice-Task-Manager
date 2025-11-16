# Enrollment server.py
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from pathlib import Path
import base64
import cv2
import numpy as np
from datetime import datetime
import json
import os

# Google OAuth imports
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
import subprocess
import threading

os.environ['OAUTHLIB_INSECURE_TRANSPORT'] = '1'

app = Flask(__name__)
app.secret_key = os.urandom(24)  # Required for sessions

# Configuration
ENROLLMENT_DATA_DIR = Path('enrollment_data')
ENROLLMENT_DATA_DIR.mkdir(exist_ok=True)

CONFIG_DIR = Path('config')
CONFIG_DIR.mkdir(exist_ok=True)

CLIENT_SECRET_FILE = CONFIG_DIR / 'client_secret.json'
USER_PROFILES_FILE = CONFIG_DIR / 'user_profiles.json'

SCOPES = ['https://www.googleapis.com/auth/tasks']

# OAuth configuration
# This must match what you set in Google Cloud Console
REDIRECT_URI = 'http://localhost:5000/oauth/callback'

# Track active enrollment sessions
active_sessions = {}

# Helper functions

def load_user_profiles():
    """Load user profiles from JSON"""
    if USER_PROFILES_FILE.exists():
        with open(USER_PROFILES_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_user_profiles(profiles):
    """Save user profiles to JSON"""
    with open(USER_PROFILES_FILE, 'w') as f:
        json.dump(profiles, f, indent=2)

# Routes

@app.route('/')
def index():
    """Landing page"""
    return render_template('index.html')

@app.route('/enroll')
def enroll_page():
    """Enrollment page"""
    return render_template('enroll.html')

@app.route('/api/start_enrollment', methods=['POST'])
def start_enrollment():
    """Initialize a new enrollment session"""
    data = request.json
    user_name = data.get('name', '').strip()
    
    if not user_name:
        return jsonify({'success': False, 'error': 'Name is required'}), 400
    
    # Check user limit (max 4 users)
    existing_users = load_user_profiles()
    if len(existing_users) >= 4 and user_name not in existing_users:
        return jsonify({
            'success': False, 
            'error': 'Maximum 4 users allowed. Please contact administrator.'
        }), 400
    
    # Create user directory
    user_dir = ENROLLMENT_DATA_DIR / user_name
    user_dir.mkdir(exist_ok=True)
    
    # Initialize session
    session_id = f"{user_name}_{int(datetime.now().timestamp())}"
    active_sessions[session_id] = {
        'name': user_name,
        'user_dir': str(user_dir),
        'frames_saved': 0,
        'start_time': datetime.now().isoformat()
    }
    
    # Store in Flask session for OAuth later
    session['enrollment_session_id'] = session_id
    session['enrolling_user_name'] = user_name
    
    print(f"\n📝 Started enrollment session for: {user_name}")
    print(f"   Session ID: {session_id}")
    print(f"   Directory: {user_dir}")
    
    return jsonify({
        'success': True,
        'session_id': session_id,
        'message': f'Enrollment started for {user_name}'
    })

@app.route('/api/upload_frame', methods=['POST'])
def upload_frame():
    """Receive and save a video frame from client"""
    data = request.json
    session_id = data.get('session_id')
    frame_data = data.get('frame')
    frame_number = data.get('frame_number', 0)
    
    if not session_id or session_id not in active_sessions:
        return jsonify({'success': False, 'error': 'Invalid session'}), 400
    
    if not frame_data:
        return jsonify({'success': False, 'error': 'No frame data'}), 400
    
    try:
        # Decode base64 image
        if ',' in frame_data:
            frame_data = frame_data.split(',')[1]
        
        img_bytes = base64.b64decode(frame_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'success': False, 'error': 'Failed to decode image'}), 400
        
        # Save frame
        session_info = active_sessions[session_id]
        user_dir = Path(session_info['user_dir'])
        filename = user_dir / f"frame_{frame_number:03d}.jpg"
        
        cv2.imwrite(str(filename), img)
        
        # Update session
        session_info['frames_saved'] += 1
        
        # Print progress
        if session_info['frames_saved'] % 10 == 0:
            print(f"   📸 Saved {session_info['frames_saved']} frames for {session_info['name']}")
        
        return jsonify({
            'success': True,
            'frames_saved': session_info['frames_saved']
        })
    
    except Exception as e:
        print(f"❌ Error saving frame: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/complete_video', methods=['POST'])
def complete_video():
    """Mark video capture as complete, ready for OAuth"""
    data = request.json
    session_id = data.get('session_id')
    
    if not session_id or session_id not in active_sessions:
        return jsonify({'success': False, 'error': 'Invalid session'}), 400
    
    session_info = active_sessions[session_id]
    frames_saved = session_info['frames_saved']
    user_name = session_info['name']
    
    print(f"\n✅ Video capture complete for {user_name}")
    print(f"   Frames saved: {frames_saved}")
    print(f"   Ready for Google OAuth")
    
    return jsonify({
        'success': True,
        'user_name': user_name,
        'frames_saved': frames_saved,
        'message': f'Video capture complete. Ready for Google sign-in.'
    })

@app.route('/oauth/start')
def oauth_start():
    """Initiate Google OAuth flow"""
    
    # Check if we have an active enrollment session
    if 'enrolling_user_name' not in session:
        return "Error: No active enrollment session", 400
    
    user_name = session['enrolling_user_name']
    
    print(f"\n🔐 Starting OAuth for: {user_name}")
    
    # Check if client_secret.json exists
    if not CLIENT_SECRET_FILE.exists():
        return f"Error: {CLIENT_SECRET_FILE} not found. Please set up Google OAuth credentials.", 500
    
    try:
        # Create OAuth flow
        flow = Flow.from_client_secrets_file(
            str(CLIENT_SECRET_FILE),
            scopes=SCOPES,
            redirect_uri=REDIRECT_URI
        )
        
        # Generate authorization URL
        authorization_url, state = flow.authorization_url(
            access_type='offline',
            include_granted_scopes='true',
            prompt='consent'  # Force consent screen to get refresh token
        )
        
        # Store state in session for verification
        session['oauth_state'] = state
        
        print(f"   Redirecting to Google OAuth...")
        print(f"   State: {state[:20]}...")
        
        # Redirect user to Google
        return redirect(authorization_url)
    
    except Exception as e:
        print(f"❌ OAuth error: {e}")
        return f"Error starting OAuth: {str(e)}", 500

@app.route('/oauth/callback')
def oauth_callback():
    """Handle OAuth callback from Google"""
    
    state = session.get('oauth_state')
    
    if not state:
        return "Error: Invalid OAuth state", 400
    
    user_name = session.get('enrolling_user_name')
    session_id = session.get('enrollment_session_id')
    
    if not user_name:
        return "Error: No active enrollment session", 400
    
    print(f"\n🔐 OAuth callback received for: {user_name}")
    
    try:
        # Create flow
        flow = Flow.from_client_secrets_file(
            str(CLIENT_SECRET_FILE),
            scopes=SCOPES,
            state=state,
            redirect_uri=REDIRECT_URI
        )
        
        # Exchange authorization code for credentials
        flow.fetch_token(authorization_response=request.url)
        
        credentials = flow.credentials
        
        print(f"   ✅ OAuth successful!")
        
        # Save credentials
        creds_filename = f"{user_name.lower()}_google_creds.json"
        creds_path = CONFIG_DIR / creds_filename
        
        with open(creds_path, 'w') as f:
            f.write(credentials.to_json())
        
        print(f"   💾 Saved credentials to: {creds_path}")
        
        # Test credentials
        print(f"   🧪 Testing credentials...")
        service = build('tasks', 'v1', credentials=credentials)
        tasklists = service.tasklists().list(maxResults=1).execute()
        print(f"   ✅ Credentials verified!")
        
        # Update user profiles
        profiles = load_user_profiles()
        profiles[user_name] = {
            'google_credentials': str(creds_path),
            'enrolled_at': datetime.now().isoformat()
        }
        save_user_profiles(profiles)
        
        print(f"   📝 Updated user profiles")
        
        # Get frames count
        frames_saved = 0
        if session_id and session_id in active_sessions:
            frames_saved = active_sessions[session_id].get('frames_saved', 0)
            del active_sessions[session_id]
        
        # Check if embeddings need regeneration
        print(f"\n🔄 Checking embeddings...")
        
        needs_update = check_if_models_need_update()
        
        if needs_update:
            print(f"   Regenerating embeddings for all users...")
            
            # Run in background
            def generate_in_background():
                success = generate_embeddings_for_user(user_name)
                if success:
                    print(f"\n✅ System ready! Embeddings updated.")
                else:
                    print(f"\n❌ Embedding generation failed - check logs")
            
            thread = threading.Thread(target=generate_in_background)
            thread.daemon = True
            thread.start()
            
            print(f"   🔄 Embedding generation running in background")
        else:
            print(f"   ✅ Embeddings already up to date")
        
        # Store success info
        session['enrollment_complete'] = True
        session['enrolled_user'] = user_name
        session['frames_saved'] = frames_saved
        session['embeddings_generating'] = needs_update
        
        # Clean up
        session.pop('oauth_state', None)
        
        return redirect(url_for('enrollment_success'))
    
    except Exception as e:
        print(f"❌ OAuth callback error: {e}")
        import traceback
        traceback.print_exc()
        return f"Error during OAuth: {str(e)}", 500

@app.route('/enrollment_success')
def enrollment_success():
    """Show enrollment success page"""
    if not session.get('enrollment_complete'):
        return redirect(url_for('index'))
    
    user_name = session.get('enrolled_user', 'Unknown')
    frames_saved = session.get('frames_saved', 0)
    embeddings_generating = session.get('embeddings_generating', False)
    
    # Clear session flags
    session.pop('enrollment_complete', None)
    session.pop('enrolled_user', None)
    session.pop('frames_saved', None)
    session.pop('embeddings_generating', None)
    session.pop('enrolling_user_name', None)
    session.pop('enrollment_session_id', None)
    session.pop('oauth_state', None)
    
    return render_template('success.html', 
                          user_name=user_name, 
                          frames_saved=frames_saved,
                          embeddings_generating=embeddings_generating)

@app.route('/api/enrolled_users', methods=['GET'])
def get_enrolled_users():
    """Get list of enrolled users"""
    users = []
    
    if ENROLLMENT_DATA_DIR.exists():
        for user_dir in ENROLLMENT_DATA_DIR.iterdir():
            if user_dir.is_dir():
                frame_count = len(list(user_dir.glob('*.jpg')))
                
                # Check if Google linked
                profiles = load_user_profiles()
                google_linked = user_dir.name in profiles
                
                users.append({
                    'name': user_dir.name,
                    'frames': frame_count,
                    'google_linked': google_linked,
                    'enrolled_at': datetime.fromtimestamp(
                        user_dir.stat().st_mtime
                    ).isoformat()
                })
    
    return jsonify({'users': users, 'total': len(users), 'max_users': 4})

def generate_embeddings_for_user(user_name):
    """
    Run embedding generation script in background
    This is called after enrollment completes
    """
    print(f"\n🔄 Starting embedding generation for {user_name}...")
    
    try:
        # Run generate_embeddings.py as subprocess
        result = subprocess.run(
            ['python3', 'generate_embeddings.py'],
            capture_output=True,
            text=True,
            cwd=str(Path.cwd())
        )
        
        if result.returncode == 0:
            print(f"\n✅ Embedding generation complete for {user_name}")
            print(result.stdout)
        else:
            print(f"\n❌ Embedding generation failed for {user_name}")
            print(result.stderr)
        
        return result.returncode == 0
        
    except Exception as e:
        print(f"❌ Error running embedding generation: {e}")
        return False

def check_if_models_need_update():
    """
    Check if we need to regenerate embeddings
    (Called when new user is enrolled or re-enrolled)
    """
    embeddings_path = Path('models/face_embeddings.pkl')
    
    if not embeddings_path.exists():
        return True  # No embeddings yet, need to generate
    
    # Check if any enrollment data is newer than embeddings
    embeddings_mtime = embeddings_path.stat().st_mtime
    
    enrollment_dir = Path('enrollment_data')
    if enrollment_dir.exists():
        for user_dir in enrollment_dir.iterdir():
            if user_dir.is_dir():
                user_mtime = user_dir.stat().st_mtime
                if user_mtime > embeddings_mtime:
                    return True  # New enrollment data
    
    return False  # Embeddings are up to date

if __name__ == '__main__':
    print("\n" + "="*60)
    print("VOICE TASK MANAGER - ENROLLMENT SERVER")
    print("="*60)

    #context = ('cert.pem', 'key.pem')
    
    # Check for client_secret.json
    if not CLIENT_SECRET_FILE.exists():
        print("\n⚠️  WARNING: client_secret.json not found!")
        print(f"   Please place it in: {CLIENT_SECRET_FILE}")
        print("   OAuth will not work without it.\n")
    else:
        print(f"\n✅ OAuth credentials found: {CLIENT_SECRET_FILE}")
    
    print("\n🌐 Starting Flask server...")
    print("   Access from browser: https://rubikpi:5000")
    print("\n   Make sure Google OAuth redirect URI is configured:")
    print("   → https://rubikpi:5000/oauth/callback")
    print("\n" + "="*60 + "\n")
    
    # Run server
    #app.run(host='0.0.0.0', port=5000, debug=True,ssl_context=context)

    app.run(host='0.0.0.0', port=5000, debug=True)
