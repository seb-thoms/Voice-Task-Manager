import os
import json
from pathlib import Path
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

# Scopes needed for Google Tasks
SCOPES = ['https://www.googleapis.com/auth/tasks']

# Paths
CONFIG_DIR = Path('config')
CLIENT_SECRET_PATH = CONFIG_DIR / 'client_secret.json'
USER_PROFILES_PATH = CONFIG_DIR / 'user_profiles.json'

print("\n" + "="*60)
print("GOOGLE ACCOUNT LINKING")
print("="*60)

def load_user_profiles():
    """Load existing user profiles or create new"""
    if USER_PROFILES_PATH.exists():
        with open(USER_PROFILES_PATH, 'r') as f:
            return json.load(f)
    return {}

def save_user_profiles(profiles):
    """Save user profiles to JSON"""
    CONFIG_DIR.mkdir(exist_ok=True)
    with open(USER_PROFILES_PATH, 'w') as f:
        json.dump(profiles, f, indent=2)

def authenticate_user(user_name):
    """
    Authenticate user's Google account via OAuth
    Opens browser on Mac via SSH tunnel
    """
    
    print(f"\n{'='*60}")
    print(f"Authenticating: {user_name}")
    print(f"{'='*60}")
    
    # Check if client secret exists
    if not CLIENT_SECRET_PATH.exists():
        print(f"\n❌ Error: {CLIENT_SECRET_PATH} not found!")
        print("Please download OAuth credentials from Google Cloud Console")
        print("and save as config/client_secret.json")
        return None
    
    # Credentials file path for this user
    token_path = CONFIG_DIR / f'{user_name.lower()}_google_creds.json'
    
    creds = None
    
    # Check if credentials already exist
    if token_path.exists():
        print(f"\n📦 Found existing credentials for {user_name}")
        try:
            creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
            print("   ✅ Loaded existing credentials")
        except Exception as e:
            print(f"   ⚠️  Error loading credentials: {e}")
            print("   Will re-authenticate...")
            creds = None
    
    # If no valid credentials, authenticate
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            print("\n🔄 Refreshing expired credentials...")
            try:
                creds.refresh(Request())
                print("   ✅ Credentials refreshed")
            except Exception as e:
                print(f"   ⚠️  Refresh failed: {e}")
                print("   Will re-authenticate...")
                creds = None
        
        if not creds:
            print(f"\n🌐 Starting OAuth flow for {user_name}...")
            print("\n" + "="*60)
            print("IMPORTANT: Browser will open on your Mac")
            print("="*60)
            print("\nSteps:")
            print("  1. Browser opens on Mac (via SSH tunnel)")
            print(f"  2. Log in with {user_name}'s Google account")
            print("  3. Grant permissions to access Google Tasks")
            print("  4. Return here after authentication")
            print("\n" + "="*60)
            
            input("\nPress ENTER when ready to open browser...")
            
            try:
                # OAuth flow - opens browser
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(CLIENT_SECRET_PATH), 
                    SCOPES
                )
                
                # This opens browser on Mac (via SSH tunnel on port 8080)
                creds = flow.run_local_server(port=8080)
                
                print("\n✅ Authentication successful!")
                
            except Exception as e:
                print(f"\n❌ Authentication failed: {e}")
                return None
    
    # Save credentials
    with open(token_path, 'w') as token_file:
        token_file.write(creds.to_json())
    
    print(f"\n💾 Saved credentials to: {token_path}")
    
    # Test credentials by accessing Tasks API
    print("\n🧪 Testing credentials...")
    try:
        service = build('tasks', 'v1', credentials=creds)
        tasklists = service.tasklists().list(maxResults=1).execute()
        print("   ✅ Credentials verified - can access Google Tasks!")
    except Exception as e:
        print(f"   ❌ Error accessing Tasks API: {e}")
        return None
    
    return str(token_path)

def link_user(user_name, email=None):
    """Link user's face to their Google account"""
    
    print(f"\n{'='*60}")
    print(f"LINKING USER: {user_name}")
    print(f"{'='*60}")
    
    # Authenticate and get credentials path
    creds_path = authenticate_user(user_name)
    
    if not creds_path:
        print(f"\n❌ Failed to authenticate {user_name}")
        return False
    
    # Load existing profiles
    profiles = load_user_profiles()
    
    # Add/update this user
    if not email:
        email = input(f"\nEnter {user_name}'s email address: ").strip()
    
    profiles[user_name] = {
        'google_credentials': creds_path,
        'email': email
    }
    
    # Save profiles
    save_user_profiles(profiles)
    
    print(f"\n{'='*60}")
    print(f"✅ {user_name} LINKED SUCCESSFULLY")
    print(f"{'='*60}")
    print(f"  Name: {user_name}")
    print(f"  Email: {email}")
    print(f"  Credentials: {creds_path}")
    print(f"{'='*60}\n")
    
    return True

def list_linked_users():
    """Show all linked users"""
    profiles = load_user_profiles()
    
    if not profiles:
        print("\n⚠️  No users linked yet")
        return
    
    print("\n" + "="*60)
    print("LINKED USERS")
    print("="*60)
    
    for name, data in profiles.items():
        creds_exist = Path(data['google_credentials']).exists()
        status = "✅" if creds_exist else "❌"
        print(f"\n{status} {name}")
        print(f"   Email: {data['email']}")
        print(f"   Credentials: {data['google_credentials']}")
        
        if creds_exist:
            # Check if credentials are valid
            try:
                creds = Credentials.from_authorized_user_file(
                    data['google_credentials'], 
                    SCOPES
                )
                if creds.valid:
                    print("   Status: Valid ✅")
                elif creds.expired:
                    print("   Status: Expired (will auto-refresh) ⚠️")
                else:
                    print("   Status: Invalid ❌")
            except:
                print("   Status: Error loading ❌")
    
    print("\n" + "="*60 + "\n")

def main():
    """Main linking interface"""
    
    print("\n" + "="*60)
    print("VOICE TASK MANAGER - GOOGLE ACCOUNT SETUP")
    print("="*60)
    
    while True:
        print("\nOptions:")
        print("  1. Link a user's Google account")
        print("  2. View linked users")
        print("  3. Re-authenticate existing user")
        print("  4. Exit")
        
        choice = input("\nEnter choice [1-4]: ").strip()
        
        if choice == '1':
            # Link new user
            user_name = input("\nEnter user name (must match face enrollment): ").strip()
            
            if not user_name:
                print("❌ Name cannot be empty")
                continue
            
            email = input(f"Enter {user_name}'s email (optional): ").strip() or None
            
            link_user(user_name, email)
        
        elif choice == '2':
            # List linked users
            list_linked_users()
        
        elif choice == '3':
            # Re-authenticate
            user_name = input("\nEnter user name to re-authenticate: ").strip()
            
            if not user_name:
                print("❌ Name cannot be empty")
                continue
            
            # Delete existing credentials
            creds_path = CONFIG_DIR / f'{user_name.lower()}_google_creds.json'
            if creds_path.exists():
                creds_path.unlink()
                print(f"🗑️  Deleted old credentials for {user_name}")
            
            link_user(user_name)
        
        elif choice == '4':
            print("\n👋 Goodbye!\n")
            break
        
        else:
            print("❌ Invalid choice")

if __name__ == "__main__":
    # Ensure config directory exists
    CONFIG_DIR.mkdir(exist_ok=True)
    
    main()