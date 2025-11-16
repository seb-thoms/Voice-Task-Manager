import pyaudio
import wave
import time
import os

print("\n" + "="*60)
print("MICROPHONE TEST - LOGITECH C920")
print("="*60)

# Audio settings for C920
DEVICE_INDEX = 0  # Your C920 microphone
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 2  # C920 is stereo, not mono!
RATE = 32000  # C920's native sample rate
RECORD_SECONDS = 5
OUTPUT_FILENAME = "test_recording.wav"

print("\nAudio settings:")
print(f"  Device: HD Pro Webcam C920 (Device {DEVICE_INDEX})")
print(f"  Format: 16-bit PCM")
print(f"  Channels: {CHANNELS} (Stereo)")
print(f"  Sample rate: {RATE} Hz")
print(f"  Duration: {RECORD_SECONDS} seconds")
print(f"  Output file: {OUTPUT_FILENAME}")

# Initialize PyAudio
print("\n📦 Initializing PyAudio...")
audio = pyaudio.PyAudio()

# Open audio stream
try:
    print("\n📡 Opening audio stream...")
    stream = audio.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        input_device_index=DEVICE_INDEX,
        frames_per_buffer=CHUNK
    )
    print("   ✅ Stream opened successfully!")
    
except Exception as e:
    print(f"   ❌ Error opening stream: {e}")
    print("\n💡 Troubleshooting:")
    print("   • Check device index (try 0, 3, 7, 8)")
    print("   • Check if microphone is in use by another app")
    print("   • Try: sudo fuser -k /dev/snd/*")
    audio.terminate()
    exit()

# Record audio
print(f"\n🎙️  RECORDING FOR {RECORD_SECONDS} SECONDS...")
print("\n" + "="*60)
print("SPEAK NOW!")
print("="*60)
print("\nSay something like:")
print("  • 'Testing microphone one two three'")
print("  • 'Remind me to buy milk'")
print("  • 'Hello this is a test recording'")
print()

frames = []
start_time = time.time()

try:
    for i in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
        data = stream.read(CHUNK, exception_on_overflow=False)
        frames.append(data)
        
        # Progress indicator
        elapsed = time.time() - start_time
        remaining = RECORD_SECONDS - elapsed
        
        # Visual progress bar
        progress = int((elapsed / RECORD_SECONDS) * 40)
        bar = '█' * progress + '░' * (40 - progress)
        
        print(f"  [{bar}] {remaining:.1f}s   ", end='\r')

except KeyboardInterrupt:
    print("\n\n⚠️  Recording interrupted by user")
except Exception as e:
    print(f"\n\n❌ Error during recording: {e}")

print("\n\n✅ Recording complete!")

# Stop and close stream
print("\n🛑 Closing stream...")
stream.stop_stream()
stream.close()
audio.terminate()

# Save to WAV file
print(f"\n💾 Saving to {OUTPUT_FILENAME}...")

try:
    wf = wave.open(OUTPUT_FILENAME, 'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(audio.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(frames))
    wf.close()
    
    # Get file info
    file_size = os.path.getsize(OUTPUT_FILENAME)
    duration = len(frames) * CHUNK / RATE
    
    print(f"   ✅ Saved successfully!")
    print(f"\n📊 File info:")
    print(f"   Size: {file_size / 1024:.1f} KB")
    print(f"   Duration: {duration:.1f} seconds")
    print(f"   Bitrate: {(file_size * 8) / duration / 1000:.1f} kbps")
    
except Exception as e:
    print(f"   ❌ Error saving file: {e}")
    exit()

# Quick audio level check
print("\n🔊 Checking audio levels...")

wf = wave.open(OUTPUT_FILENAME, 'rb')
audio_data = wf.readframes(wf.getnframes())
wf.close()

# Convert to numpy array
import numpy as np
audio_array = np.frombuffer(audio_data, dtype=np.int16)

# Calculate stats
max_amplitude = np.abs(audio_array).max()
avg_amplitude = np.abs(audio_array).mean()
max_possible = 32767  # 16-bit max

print(f"   Max amplitude: {max_amplitude} / {max_possible} ({max_amplitude/max_possible*100:.1f}%)")
print(f"   Avg amplitude: {avg_amplitude:.0f}")

if max_amplitude < 1000:
    print("\n   ⚠️  WARNING: Audio level is very low!")
    print("      • Speak louder")
    print("      • Move closer to microphone")
    print("      • Check microphone gain/volume settings")
elif max_amplitude > 30000:
    print("\n   ⚠️  WARNING: Audio might be clipping (too loud)!")
    print("      • Speak softer")
    print("      • Move farther from microphone")
    print("      • Reduce microphone gain")
else:
    print("\n   ✅ Audio levels look good!")

print("\n" + "="*60)
print("TEST COMPLETE")
print("="*60)
print(f"\n✅ Audio recorded to: {OUTPUT_FILENAME}")
print("\n📥 Next steps:")
print("   1. Transfer file to Mac:")
print(f"      scp user@pi:~/voice-task-manager/{OUTPUT_FILENAME} ~/Desktop/")
print("   2. Play on Mac:")
print(f"      open ~/Desktop/{OUTPUT_FILENAME}")
print("   3. Verify you can hear yourself clearly")
print("\n" + "="*60 + "\n")