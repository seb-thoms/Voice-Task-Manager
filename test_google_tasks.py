# test_google_tasks.py
import json
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

# Load user profiles
with open('config/user_profiles.json', 'r') as f:
    profiles = json.load(f)

# Test each user
for name, data in profiles.items():
    print(f"\nTesting {name}...")
    
    # Load credentials
    creds = Credentials.from_authorized_user_file(
        data['google_credentials'],
        ['https://www.googleapis.com/auth/tasks']
    )
    
    # Create service
    service = build('tasks', 'v1', credentials=creds)
    
    # List task lists
    results = service.tasklists().list().execute()
    lists = results.get('items', [])
    
    print(f"  ✅ Can access {name}'s Google Tasks")
    print(f"     Task lists: {len(lists)}")
    
    # Create a test task
    task = {
        'title': f'Test face embed task from Voice Task Manager - {name}'
    }
    
    result = service.tasks().insert(
        tasklist='@default',
        body=task
    ).execute()
    
    print(f"  ✅ Created test task: {result['title']}")
    print(f"     Task ID: {result['id']}")

print("\n✅ All users can access Google Tasks!")