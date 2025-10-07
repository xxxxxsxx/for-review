import os
import re
import json
import asyncio
import traceback
import time
import tempfile
import subprocess
import cv2
import whisper
import numpy as np
import requests
import yt_dlp
from tqdm import tqdm
from urllib.parse import urlparse, parse_qs
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError
# from DrissionPage import ChromiumOptions, ChromiumPage  # Only needed for dataset creation with comments
# from googleapiclient.discovery import build  # Only needed for dataset creation with YouTube comments
from pydub import AudioSegment
from pydub.silence import detect_nonsilent
import librosa
from scipy.signal import find_peaks

# Configuration section
INPUT_JSON = ''                    # Path to input JSON file
COMMENTS_OUTPUT_JSON = ''          # Path to save comments JSON output
FRAMES_OUTPUT_JSON = ''            # Path to save frames and transcription JSON output
DOWNLOAD_DIR = ''                  # Directory for temporary video downloads
OUTPUT_FOLDER = ''                 # Directory for frame extraction and transcription output

# Douyin configuration - Only for dataset creation with comments
# DOUYIN_USER_DATA_PATH = r''        # Douyin browser user data path

# YouTube configuration - Only for dataset creation with comments
# YOUTUBE_API_KEY = ""               # YouTube Data API key

# Video processing configuration
FPS = 1                           # Normal frame rate
HIGHLIGHT_FPS = 15                # Frame rate for highlight sections
WHISPER_MODEL_NAME = "base"       # Whisper model name

# Audio highlight detection parameters
TEMPO_THRESHOLD = 1.2             # Beat intensity threshold
ENERGY_THRESHOLD = 0.7            # Energy threshold
HIGHLIGHT_WINDOW = 3.0            # Highlight window duration in seconds

# Utility functions
def is_douyin_url(url):
    """Check if URL belongs to Douyin platform"""
    return 'douyin.com' in url or 'dy.douyin.com' in url

def is_youtube_url(url):
    """Check if URL belongs to YouTube platform"""
    return 'youtube.com' in url or 'youtu.be' in url

def extract_video_id_youtube(video_url):
    """Extract video ID from YouTube URL"""
    if 'shorts' in video_url:
        return video_url.split('/')[-1]
    elif 'watch?v=' in video_url:
        return video_url.split('v=')[-1].split('&')[0]
    else:
        parsed = urlparse(video_url)
        return parse_qs(parsed.query).get('v', [''])[0]

def sanitize_filename(filename):
    """Remove illegal characters from filename"""
    return re.sub(r'[<>:"/\\|?*]', '_', filename)

# Audio analysis functions
def extract_audio_for_analysis(video_path):
    """Extract audio from video for analysis"""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    audio_path = tmp.name
    tmp.close()
    cmd = ["ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-y", audio_path]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return audio_path

def detect_audio_highlights(audio_path):
    """Detect audio highlight sections using beat tracking and energy analysis"""
    try:
        # Load audio
        y, sr = librosa.load(audio_path, sr=22050)
        
        # Calculate beat intensity
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        beat_times = librosa.beat.beat_track(y=y, sr=sr, units='time')[1]
        
        # Calculate short-time energy
        hop_length = 512
        frame_length = 2048
        energy = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
        times = librosa.frames_to_time(np.arange(len(energy)), sr=sr, hop_length=hop_length)
        
        # Detect energy peaks
        energy_peaks, _ = find_peaks(energy, height=np.percentile(energy, 80))
        energy_peak_times = times[energy_peaks]
        
        # Calculate spectral centroid for brightness
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        centroid_times = librosa.frames_to_time(np.arange(len(spectral_centroids)), sr=sr, hop_length=hop_length)
        
        # Combine highlight timestamps
        highlight_times = []
        
        # Add high beat intensity timestamps
        if tempo > 120:  # Fast tempo music
            highlight_times.extend(beat_times[::4])  # Every 4th beat
        
        # Add energy peak timestamps
        highlight_times.extend(energy_peak_times)
        
        # Add spectral centroid change timestamps
        centroid_diff = np.diff(spectral_centroids)
        centroid_peaks, _ = find_peaks(np.abs(centroid_diff), height=np.percentile(np.abs(centroid_diff), 85))
        if len(centroid_peaks) > 0:
            highlight_times.extend(centroid_times[centroid_peaks])
        
        # Remove duplicates and sort
        highlight_times = sorted(list(set(highlight_times)))
        
        # Expand to time windows
        highlight_windows = []
        for t in highlight_times:
            start = max(0, t - HIGHLIGHT_WINDOW/2)
            end = min(len(y)/sr, t + HIGHLIGHT_WINDOW/2)
            highlight_windows.append((start, end))
        
        # Merge overlapping windows
        if highlight_windows:
            merged_windows = [highlight_windows[0]]
            for start, end in highlight_windows[1:]:
                if start <= merged_windows[-1][1]:
                    merged_windows[-1] = (merged_windows[-1][0], max(merged_windows[-1][1], end))
                else:
                    merged_windows.append((start, end))
            highlight_windows = merged_windows
        
        return highlight_windows
    
    except Exception as e:
        print(f"[Warning] Audio highlight detection failed: {e}")
        return []

def detect_visual_highlights(video_path):
    """Detect visual highlight sections using frame difference analysis"""
    try:
        cap = cv2.VideoCapture(video_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / video_fps
        
        # Calculate frame differences
        frame_diffs = []
        prev_frame = None
        frame_times = []
        
        frame_count = 0
        while cap.isOpened() and frame_count < total_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if prev_frame is not None:
                # Calculate frame difference
                diff = cv2.absdiff(prev_frame, gray)
                diff_score = np.mean(diff)
                frame_diffs.append(diff_score)
                frame_times.append(frame_count / video_fps)
            
            prev_frame = gray
            frame_count += 1
            
            # Skip frames for performance
            for _ in range(5):
                cap.read()
                frame_count += 5
        
        cap.release()
        
        if not frame_diffs:
            return []
        
        # Detect motion peaks
        frame_diffs = np.array(frame_diffs)
        motion_peaks, _ = find_peaks(frame_diffs, height=np.percentile(frame_diffs, 80))
        
        # Convert to time windows
        highlight_windows = []
        for peak_idx in motion_peaks:
            if peak_idx < len(frame_times):
                t = frame_times[peak_idx]
                start = max(0, t - HIGHLIGHT_WINDOW/2)
                end = min(duration, t + HIGHLIGHT_WINDOW/2)
                highlight_windows.append((start, end))
        
        # Merge overlapping windows
        if highlight_windows:
            highlight_windows.sort()
            merged_windows = [highlight_windows[0]]
            for start, end in highlight_windows[1:]:
                if start <= merged_windows[-1][1]:
                    merged_windows[-1] = (merged_windows[-1][0], max(merged_windows[-1][1], end))
                else:
                    merged_windows.append((start, end))
            highlight_windows = merged_windows
        
        return highlight_windows
    
    except Exception as e:
        print(f"[Warning] Visual highlight detection failed: {e}")
        return []

# ============================================================================
# COMMENT PROCESSING FUNCTIONS - ONLY FOR DATASET CREATION
# Uncomment these functions when creating datasets that require comment data
# ============================================================================

# Douyin comment processing functions - Only for dataset creation
"""
def collect_comments_douyin(comments, seen_ids):
    # Collect Douyin comments - Only for dataset creation
    result = []
    for comment in comments:
        try:
            cid = comment['cid']
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            text = comment['text']
            digg_count = comment['digg_count']
            result.append({'text': text, 'digg_count': digg_count})
        except Exception as e:
            print(f"Warning: Failed to process comment: {e}")
    return result

def scroll_real_comment_container(driver):
    # Scroll Douyin comment container - Only for dataset creation
    scroll_script = '''
        let ele = document.querySelector('div[data-e2e="comment-list"]');
        while (ele && ele.scrollHeight <= ele.clientHeight) {
            ele = ele.parentElement;
        }
        if (ele) {
            ele.scrollTo(0, ele.scrollHeight);
            ele.dispatchEvent(new Event('scroll'));
            return ele.scrollHeight;
        } else {
            return -1;
        }
    '''
    return driver.run_js(scroll_script)
"""

async def get_aweme_detail(share_url):
    """Get Douyin video details"""
    aweme_detail = None
    found_event = asyncio.Event()

    async def intercept_aweme_response(response):
        nonlocal aweme_detail
        try:
            if 'application/json' in response.headers.get('content-type', '').lower():
                json_body = await response.json()
                if isinstance(json_body, dict) and 'aweme_detail' in json_body:
                    aweme_detail = json_body['aweme_detail']
                    found_event.set()
        except:
            pass

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(java_script_enabled=True)
        page = await context.new_page()
        page.on("response", intercept_aweme_response)

        async def navigate_and_wait():
            try:
                await page.goto(share_url, wait_until="networkidle", timeout=60000)
            except TimeoutError:
                pass

        task = asyncio.create_task(navigate_and_wait())

        try:
            await asyncio.wait_for(found_event.wait(), timeout=15)
        except asyncio.TimeoutError:
            print(f"[Warning] Failed to retrieve aweme_detail from: {share_url}")

        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as e:
                print(f"[Warning] Exception during navigate_and_wait: {e}")

        try: await page.close()
        except: pass
        try: await context.close()
        except: pass
        try: await browser.close()
        except: pass

    return aweme_detail

def download_video_douyin(video_url, filename):
    """Download Douyin video"""
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        response = requests.get(video_url, headers=headers, stream=True, timeout=30)
        with open(filename, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        return os.path.exists(filename) and os.path.getsize(filename) > 0
    except Exception as e:
        print(f"[Error] Download failed: {e}")
        return False

async def process_douyin_video(item, download_dir):
    """Process single Douyin video"""
    video_url = item.get("video_url", "")
    video_id = item.get("id", "")
    
    print(f"\nProcessing Douyin: ID={video_id}")
    
    # Get video details
    aweme = await get_aweme_detail(video_url)
    if not aweme:
        print("[Failed] Could not get aweme_detail")
        return None
    
    # Extract video description
    desc = aweme.get("desc", "")
    item["video_introduction"] = desc
    
    # Download video
    video_urls = aweme.get("video", {}).get("play_addr", {}).get("url_list", [])
    if not video_urls:
        print("[Failed] No playback URL found")
        return None
    
    download_url = video_urls[0]
    safe_filename = f"{video_id}.mp4"
    filepath = os.path.join(download_dir, safe_filename)
    
    success = download_video_douyin(download_url, filepath)
    if not success:
        print(f"[Failed] Video download failed: {download_url}")
        return None
    
    print(f"[Done] Video saved to: {filepath}")
    
    # ========================================================================
    # COMMENT EXTRACTION - ONLY FOR DATASET CREATION
    # Uncomment this section when creating datasets that require comment data
    # ========================================================================
    """
    # Get comments - Only for dataset creation
    co = ChromiumOptions()
    co.headless(True)
    if DOUYIN_USER_DATA_PATH:
        co.set_user_data_path(DOUYIN_USER_DATA_PATH)
    
    driver = ChromiumPage(co)
    comment_api = 'aweme/v1/web/comment/list/'
    
    seen_ids = set()
    collected = []
    
    try:
        driver.listen.start(comment_api)
        driver.get(video_url)
        time.sleep(5)
        
        # Scroll to load comments
        for _ in range(50):
            scroll_real_comment_container(driver)
            time.sleep(1)
            
            try:
                while True:
                    resp = driver.listen.wait(timeout=1)
                    if comment_api in resp.url:
                        data = resp.response.body
                        comments = data.get('comments', [])
                        if comments:
                            new_comments = collect_comments_douyin(comments, seen_ids)
                            collected.extend(new_comments)
                        break
            except Exception:
                continue
        
        driver.listen.stop()
        driver.quit()
        
        # Sort comments by like count
        collected = sorted(collected, key=lambda x: x['digg_count'], reverse=True)
        top_comments = collected[:5]
        
        # Add comments to result
        for i, comment in enumerate(top_comments, start=1):
            item[f"comment_{i}"] = comment['text']
            item[f"C{i}_generation_method"] = ""
            item[f"C{i}_label"] = ""
        
        item["comment_image"] = []
        
    except Exception as e:
        print(f"[Error] Failed to get comments: {e}")
        try:
            driver.quit()
        except:
            pass
    """
    
    return item

# YouTube processing functions
def download_video_youtube(url, save_id, download_dir):
    """Download YouTube video"""
    video_path = os.path.join(download_dir, f'{save_id}.mp4')
    ydl_opts = {
        'format': 'best[ext=mp4]/best',
        'outtmpl': video_path,
        'quiet': True,
        'noplaylist': True,
        'skip_download': False,
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_description = info.get("description", "")
            return video_description, video_path
    except Exception as e:
        print(f"[Error] Failed to download video {save_id}: {e}")
        return "Download failed or description unavailable", None

# ============================================================================
# YOUTUBE COMMENT PROCESSING FUNCTIONS - ONLY FOR DATASET CREATION
# Uncomment these functions when creating datasets that require comment data
# ============================================================================

"""
def get_youtube_video_info(video_id, api_key):
    # Get YouTube video information - Only for dataset creation
    try:
        youtube = build('youtube', 'v3', developerKey=api_key)
        response = youtube.videos().list(
            part='snippet',
            id=video_id
        ).execute()
        if response['items']:
            snippet = response['items'][0]['snippet']
            return snippet.get('description', ''), snippet.get('title', '')
    except Exception as e:
        print(f"[Error] Failed to get video info: {video_id}", e)
    return "", ""

def get_youtube_top_comments(video_id, api_key, max_count=5):
    # Get YouTube top comments - Only for dataset creation
    youtube = build('youtube', 'v3', developerKey=api_key)
    comments = []
    next_page_token = None
    try_count = 0

    while len(comments) < 200:
        try:
            response = youtube.commentThreads().list(
                part='snippet',
                videoId=video_id,
                maxResults=100,
                pageToken=next_page_token,
                textFormat='plainText'
            ).execute()

            for item in response.get('items', []):
                snippet = item['snippet']['topLevelComment']['snippet']
                comments.append({
                    'text': snippet.get('textDisplay', ''),
                    'likeCount': snippet.get('likeCount', 0)
                })

            next_page_token = response.get('nextPageToken')
            if not next_page_token:
                break
        except Exception as e:
            try_count += 1
            print(f"[Warning] Retry {try_count} for comments: {video_id}", e)
            if try_count >= 3:
                break
            time.sleep(1)

    sorted_comments = sorted(comments, key=lambda x: x['likeCount'], reverse=True)
    return sorted_comments[:max_count]
"""

def process_youtube_video(item, download_dir):
    """Process single YouTube video"""
    video_url = item.get("video_url", "")
    video_id_input = item.get("id", "")
    
    print(f"\nProcessing YouTube: ID={video_id_input}")
    
    # Extract YouTube video ID
    youtube_video_id = extract_video_id_youtube(video_url)
    
    # Download video
    description, video_path = download_video_youtube(video_url, video_id_input, download_dir)
    if not video_path:
        return None
    
    # ========================================================================
    # COMMENT AND API EXTRACTION - ONLY FOR DATASET CREATION
    # Uncomment this section when creating datasets that require comment data
    # ========================================================================
    """
    # Get video information - Only for dataset creation
    if YOUTUBE_API_KEY:
        api_description, title = get_youtube_video_info(youtube_video_id, YOUTUBE_API_KEY)
        if api_description:
            description = api_description
        item["video_introduction"] = title or description
        
        # Get comments - Only for dataset creation
        try:
            top_comments = get_youtube_top_comments(youtube_video_id, YOUTUBE_API_KEY)
            for i, comment in enumerate(top_comments, start=1):
                item[f"comment_{i}"] = comment['text']
                item[f"C{i}_label"] = ""
        except Exception as e:
            print(f"[Error] Failed to get comments: {e}")
    else:
        item["video_introduction"] = description
    """
    
    # Set basic video information without API calls
    item["video_introduction"] = description
    item["video_description"] = description
    
    print(f"[Done] YouTube video processed: {video_path}")
    return item

# Video frame extraction functions
def extract_audio_for_transcription(video_path):
    """Extract audio for transcription"""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    audio_path = tmp.name
    tmp.close()
    cmd = ["ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-y", audio_path]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return audio_path

def transcribe_audio(audio_path, model):
    """Transcribe audio to text"""
    try:
        result = model.transcribe(audio_path, fp16=False)
        return result["text"]
    except Exception as e:
        print(f"[Error] Transcription failed: {e}")
        return ""

def save_frames_with_highlights(video_path, output_dir, fps, highlight_fps, audio_highlights, visual_highlights):
    """Save frames based on highlight detection results"""
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / video_fps
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Merge audio and visual highlight windows
    all_highlights = audio_highlights + visual_highlights
    
    # Merge overlapping highlight windows
    if all_highlights:
        all_highlights.sort()
        merged_highlights = [all_highlights[0]]
        for start, end in all_highlights[1:]:
            if start <= merged_highlights[-1][1]:
                merged_highlights[-1] = (merged_highlights[-1][0], max(merged_highlights[-1][1], end))
            else:
                merged_highlights.append((start, end))
        all_highlights = merged_highlights
    
    frame_paths = []
    frame_count = 0
    saved_count = 0
    
    # Calculate frame timing
    while cap.isOpened() and frame_count < total_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        current_time = frame_count / video_fps
        
        # Check if current time is within highlight window
        is_highlight = any(start <= current_time <= end for start, end in all_highlights)
        
        # Choose frame rate based on highlight status
        target_fps = highlight_fps if is_highlight else fps
        interval = int(video_fps / target_fps)
        
        # Save frame
        if frame_count % interval == 0:
            filename = f"{saved_count+1}.jpg"
            img_path = os.path.join(output_dir, filename)
            cv2.imwrite(img_path, frame)
            frame_paths.append(os.path.abspath(img_path))
            saved_count += 1
        
        frame_count += 1
    
    cap.release()
    print(f"[Info] Extracted {saved_count} frames, {len(all_highlights)} highlight windows detected")
    return frame_paths

def process_video_frames_and_audio(video_path, output_dir, video_name, model):
    """Process video frame extraction and audio transcription"""
    video_output_dir = os.path.join(output_dir, video_name)
    os.makedirs(video_output_dir, exist_ok=True)
    
    # Audio transcription
    print(f"[Info] Transcribing audio for {video_name}...")
    audio_path = extract_audio_for_transcription(video_path)
    full_transcript = transcribe_audio(audio_path, model)
    
    # Save transcription file
    txt_path = os.path.join(video_output_dir, "transcription.txt")
    with open(txt_path, "w", encoding="utf-8") as tf:
        tf.write(full_transcript)
    
    # Highlight detection
    print(f"[Info] Detecting highlights for {video_name}...")
    analysis_audio_path = extract_audio_for_analysis(video_path)
    audio_highlights = detect_audio_highlights(analysis_audio_path)
    visual_highlights = detect_visual_highlights(video_path)
    
    # Clean up temporary audio files
    try:
        os.remove(audio_path)
        os.remove(analysis_audio_path)
    except:
        pass
    
    # Frame extraction
    print(f"[Info] Extracting frames for {video_name}...")
    frame_dir = os.path.join(video_output_dir, "frames")
    frame_paths = save_frames_with_highlights(
        video_path, frame_dir, FPS, HIGHLIGHT_FPS, 
        audio_highlights, visual_highlights
    )
    
    return frame_paths, full_transcript

# Main pipeline
async def main():
    """Main processing pipeline"""
    print("Starting unified video processing pipeline...")
    print("[Note] Comment extraction is disabled - only video and transcription processing enabled")
    
    # Create necessary directories
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    # Load input JSON
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        video_list = json.load(f)
    
    # Initialize Whisper model
    print("Loading Whisper model...")
    whisper_model = whisper.load_model(WHISPER_MODEL_NAME)
    
    processed_videos = []
    # comments_results = []  # Disabled for non-dataset usage
    frames_results = []
    
    print(f"\nProcessing {len(video_list)} videos...\n")
    
    # Stage 1: Download videos (comments extraction disabled)
    for item in tqdm(video_list, desc="Downloading videos", unit="video"):
        video_url = item.get("video_url", "")
        
        if is_douyin_url(video_url):
            result = await process_douyin_video(item, DOWNLOAD_DIR)
        elif is_youtube_url(video_url):
            result = process_youtube_video(item, DOWNLOAD_DIR)
        else:
            print(f"[Warning] Unknown platform for URL: {video_url}")
            continue
        
        if result:
            processed_videos.append(result)
            
            # ================================================================
            # COMMENT DATA PREPARATION - ONLY FOR DATASET CREATION
            # Uncomment this section when creating datasets that require comment data
            # ================================================================
            """
            # Prepare comments data - Only for dataset creation
            comments_item = {
                "id": result.get("id", ""),
                "video_url": result.get("video_url", ""),
                "video_introduction": result.get("video_introduction", "")
            }
            
            # Add comments
            for i in range(1, 6):
                comment_key = f"comment_{i}"
                label_key = f"C{i}_label"
                method_key = f"C{i}_generation_method"
                if comment_key in result:
                    comments_item[comment_key] = result[comment_key]
                if label_key in result:
                    comments_item[label_key] = result[label_key]
                if method_key in result:
                    comments_item[method_key] = result[method_key]
            
            if "comment_image" in result:
                comments_item["comment_image"] = result["comment_image"]
            
            comments_results.append(comments_item)
            """
    
    # Stage 2: Video frame extraction and audio transcription
    print(f"\nProcessing frames and audio for {len(processed_videos)} videos...\n")
    
    for item in tqdm(processed_videos, desc="Frame extraction", unit="video"):
        video_id = item.get("id", "")
        video_file = f"{video_id}.mp4"
        video_path = os.path.join(DOWNLOAD_DIR, video_file)
        
        if not os.path.exists(video_path):
            print(f"[Warning] Video file not found: {video_path}")
            continue
        
        try:
            # Process frame extraction and transcription
            frame_paths, transcript = process_video_frames_and_audio(
                video_path, OUTPUT_FOLDER, video_id, whisper_model
            )
            
            # Build frames result
            frames_item = {
                "id": video_id,
                "video_url": item.get("video_url", ""),
                "video_introduction": item.get("video_introduction", ""),
                "label": item.get("label", ""),
                "image": frame_paths,
                "all_transcription": transcript
            }
            
            frames_results.append(frames_item)
            
        except Exception as e:
            print(f"[Error] Failed to process video {video_id}: {e}")
            traceback.print_exc()
    
    # Clean up downloaded videos
    try:
        for file in os.listdir(DOWNLOAD_DIR):
            if file.endswith('.mp4'):
                os.remove(os.path.join(DOWNLOAD_DIR, file))
        os.rmdir(DOWNLOAD_DIR)
    except:
        pass
    
    # Sort results by ID
    # comments_results.sort(key=lambda x: str(x["id"]))  # Disabled for non-dataset usage
    frames_results.sort(key=lambda x: str(x["id"]))
    
    # Save final results
    # Note: Comments output is disabled for non-dataset usage
    # with open(COMMENTS_OUTPUT_JSON, 'w', encoding='utf-8') as f:
    #     json.dump(comments_results, f, ensure_ascii=False, indent=4)
    
    with open(FRAMES_OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(frames_results, f, ensure_ascii=False, indent=4)
    
    print(f"\nProcessing complete!")
    # print(f"Comments data saved to: {COMMENTS_OUTPUT_JSON}")  # Disabled for non-dataset usage
    print(f"Frames and transcription data saved to: {FRAMES_OUTPUT_JSON}")
    print(f"Successfully processed {len(frames_results)} videos")
    print("[Note] Comment extraction was disabled - only video frames and transcription were processed")

if __name__ == "__main__":
    asyncio.run(main())