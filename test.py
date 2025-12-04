# test_instance.py
from youtube_transcript_api import YouTubeTranscriptApi

video_id = "D0D4Pa22iG0"

try:
    # Try creating an instance
    api = YouTubeTranscriptApi()
    print(f"Created instance: {api}")
    print(f"Instance methods: {[m for m in dir(api) if not m.startswith('_')]}")
    
    # Try list with instance
    transcript_list = api.list(video_id)
    print(f"Got transcript list!")
    
    # Find English transcript
    transcript = transcript_list.find_transcript(['en'])
    
    # Fetch the actual data
    transcript_data = transcript.fetch()
    print(f"Success! Got {len(transcript_data)} entries")
    print(f"First entry: {transcript_data[0]}")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()