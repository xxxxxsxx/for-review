### Introduction

A comprehensive video processing pipeline that handles video downloading, frame extraction, transcription, description generation, and comment generation for both Douyin and YouTube platforms.

## Quick Start Guide

### Step 1: Prepare Video URLs

First, find videos from Douyin or YouTube. Video URLs should be in these formats:
- **Douyin**: `https://www.douyin.com/video/7529069478916934931`
- **YouTube**: `https://www.youtube.com/watch?v=VIDEO_ID` or `https://youtu.be/VIDEO_ID`

⚠️ **Important**: When adding videos to `data/input_videos.json`, ensure all videos are from the **same platform** for each processing batch.

### Step 2: Configure Input Data

Create `data/input_videos.json` with your video list:

```json
[
  {
    "id": "1",
    "video_url": "input your video url"
  },
  {
    "id": "2", 
    "video_url": ""
  }
]
```

### Step 3: Configure the Pipeline

1. **Set OpenAI API Key**: In `code/main.py`, find the "Load default configuration" section and set your OpenAI API key.

2. **Configure Dataset Paths**: In `code/main.py` under "Load default configuration" → "Stage 3: Comment generation", set:
   - `comment_samples_folder`: Path to comment style templates
   - `video_samples_folder`: Path to video sample data

3. **Modify Output Paths** (Optional): In the "Load default configuration" section, modify file names and save paths as needed.

### Step 4: Run the Pipeline

```bash
python code/main.py
```

## Video and Comment Classification

### Chinese Categories

**视频评论分类**
1. **押韵** - 像rap或者歌曲一样押韵
2. **梗应用** - 用热门的网络梗来评论
3. **谐音** - 用两个读音相似的字来生成评论，制作意想不到的效果
4. **反话** - 说反话
5. **普通幽默** - 普通的幽默评论
6. **视频内容抽取** - 结合视频内容来生成评论，会具体提到视频中的某一个情景或是人物或是物品

**视频分类**
1. **搞笑短剧类**
2. **日常生活段子类**
3. **动物搞笑类**
4. **幽默解说类**
5. **脱口秀表演相声表演类**

**梗应用要求**: 模型从视频提取名词，然后搜索相关的梗来生成评论。

### English Categories

**Video Comment Categories**
1. **Rhyming** - Comments that rhyme like a rap or a song
2. **Meme Application** - Comments that use trending internet memes
3. **Puns (Homophones)** - Comments that play with homophones or similar-sounding words to create unexpected effects
4. **Sarcasm (Irony)** - Comments that say the opposite of what they mean
5. **Plain Humor** - Regular humorous comments without complex language tricks
6. **Content Extraction** - Comments that refer directly to specific scenes, people, or objects from the video

**Video Categories**
1. **Comedy Skits** - Short humorous performances or sketches
2. **Daily Life Jokes** - Relatable, funny moments from everyday life
3. **Funny Animal Videos** - Animal-centered humorous content
4. **Humorous Commentary** - Voiceover or narration with a humorous take on the video
5. **Talk Shows / Stand-Up Comedy / Cross-Talk** - Live stage performances with humor and wit

**Instruction for Meme Application**: For meme-based comments, the model is expected to extract nouns from the video content and search for related memes or meme phrases to generate a fitting and humorous comment.

## Dataset Creation (Advanced)

If you want to generate comments for video types beyond the provided categories, we recommend expanding the dataset for better results.

### Dataset Creation Process

1. **Prepare Dataset Input**: Create `data/input_videos_*for_*dataset.json` with video URLs and manually fill in video classifications in the `label` field.

2. **Configure Dataset Scripts**: 
   - Set up `code/data_preprocessing.py` and `code/video_to_text.py` for dataset creation
   - Note: Comment dataset creation is commented out in `code/data_preprocessing.py`

3. **Manual Annotation**: Manually annotate the video comment types to create the comment dataset.

4. **Generate Video Dataset**: 
   - Input the JSON file containing frame image information into `code/video_to_text.py`
   - **Important**: Comment out the Video Classification section in the code
   - This generates the video dataset

5. **Classify Dataset**: Use the `code/sample_classify` scripts to classify the dataset for comment generation.

### Dataset Creation Workflow

```
Input Videos → Data Preprocessing → Manual Annotation → Video Description → Dataset Classification → Comment Generation
```

## Evaluation

We provide evaluation tools and sample results for assessing generation quality.

### Using the Evaluation Scripts

Simply input the corresponding file paths into the evaluation scripts to view results:

```bash
python code/evaluate.py
```

The evaluation covers:
- **Length Score**: Comment length appropriateness
- **Relevance Score**: Topical relevance to video content  
- **Naturalness Score**: Similarity to human-written comments
- **Total Score**: Combined quality metric

## Features

- **Video Preprocessing**: Download videos, extract frames with highlight detection, and generate transcriptions
- **Description Generation**: Generate detailed video descriptions using GPT-4 Vision
- **Video Classification**: Automatically classify videos into categories
- **Comment Generation**: Generate contextual comments using various styles and memes
- **Multi-platform Support**: Works with both Douyin and YouTube videos
- **Configurable Pipeline**: Skip stages, customize parameters, and save configurations

## Pipeline Stages

1. **Data Preprocessing** (`data_preprocessing.py`)
   - Video downloading from Douyin/YouTube
   - Intelligent frame extraction with highlight detection
   - Audio transcription using Whisper
   - Audio and visual highlight analysis

2. **Video Description Generation** (`video_to_text.py`)
   - Generate detailed video descriptions using GPT-4 Vision
   - Automatic video classification
   - Support for both Chinese and English content

3. **Comment Generation** (`Video_comment_generation.py`)
   - Generate contextual comments based on video content
   - Support for multiple comment styles (humor, memes, etc.)
   - Hot meme integration and caching

4. **Utility Functions** (`utils.py`)
   - **Comment Classification**: Group comments by labels for analysis
   - **Video Sample Classification**: Split videos by categories
   - **Comment Evaluation**: Score generated comments on relevance, naturalness, and quality

## Installation

### Prerequisites

- Python 3.10 or higher
- FFmpeg (for video/audio processing)
- OpenAI API key

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Install Playwright (for web automation)

```bash
playwright install
```

### Install FFmpeg

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

**Windows:**
Download from [FFmpeg website](https://ffmpeg.org/download.html) and add to PATH.

## Quick Start

### 1. Create Configuration File

```bash
python main_pipeline.py --create-config
```

This creates `config_sample.json`. Edit it with your settings:

```json
{
  "description": {
    "openai_api_key": "your-openai-api-key-here"
  },
  "comment_generation": {
    "openai_api_key": "your-openai-api-key-here"
  }
}
```

### Quick Start

```bash
python code/main.py
```

### 2. Prepare Input Data

Create `data/input_videos.json` with your video list:

```json
[
  {
    "id": "1",
    "video_url": ""
  },
  {
    "id": "2", 
    "video_url": ""
  }
]
```

### 3. Run Complete Pipeline

```bash
python main_pipeline.py -c config.json
```

### 4. Run Individual Stages

```bash
# Skip preprocessing (if you already have frames)
python main_pipeline.py --skip-preprocessing

# Skip description generation
python main_pipeline.py --skip-description

# Skip comment generation
python main_pipeline.py --skip-comments

# Run with utilities (classification and evaluation)
python main_pipeline.py --run-utilities
```

## Configuration

### Key Configuration Options

```json
{
  "input_json": "data/input_videos.json",
  "output_dir": "results",
  
  "preprocessing": {
    "fps": 1,
    "highlight_fps": 15,
    "whisper_model": "base"
  },
  
  "description": {
    "openai_api_key": "your-key",
    "model": "gpt-4o",
    "frame_interval": 3
  },
  
  "comment_generation": {
    "openai_api_key": "your-key",
    "model": "gpt-4o",
    "max_workers": 8
  },
  
  "utilities": {
    "comment_classification": {
      "enabled": true,
      "input_file": "results/generated_comments.json",
      "output_folder": "results/classified_comments/"
    },
    "video_sample_classification": {
      "enabled": true,
      "input_file": "temp/video_descriptions.json", 
      "output_folder": "results/classified_videos/"
    },
    "comment_evaluation": {
      "enabled": true,
      "input_files": ["results/generated_comments.json"],
      "sample_file": "dataset/sample/comment_samples.json",
      "output_file": "results/evaluation_results.csv",
      "openai_api_key": "your-key"
    }
  },
  
  "pipeline": {
    "skip_preprocessing": false,
    "skip_description": false,
    "skip_comments": false,
    "run_utilities": false,
    "cleanup_temp": true
  }
}
```

## Directory Structure

```
project/
├── code/
│   ├── main.py                      # Main pipeline script
│   ├── data_preprocessing.py        # Stage 1: Video preprocessing
│   ├── video_to_text.py            # Stage 2: Description generation
│   ├── Video_comment_generation.py # Stage 3: Comment generation
│   ├── requirements.txt                # Dependencies
│   └── sample_classify/             # Dataset classification scripts
├── data/
│   ├── input_videos.json          # Input video list
│   └──input_videos_for_dataset.json # Dataset creation input
├── dataset/
│   └── sample/
│       ├── comment_smaple/  # Comment style templates
│       ├── video_sample/  # Video sample data
│       ├── douyin_comments_sample.json    # Chinese reference data
│       ├── douyin_video_sample.json    # Chinese reference data
│       ├── youtube_comments_sample.json    # English reference data
│       └── youtube_video_sample.json   # English reference data
├── evaluation/
│   ├── evaluate.py              # Evaluation script
│   ├── scores2.csv              # evaluation result
│   └── scores.csv               # evaluation result
├── resources/
│   └── hot_memes/               # Cached meme data
├── temp/                        # Temporary files (auto-cleaned)
└── results/                     # Final outputs
    ├── douyin/                  # Generated comments for Douyin platform
    └── youtube/                 # Generated comments for Youtube platform

## Output Files

### 1. Frames and Transcription (`temp/frames_and_transcription.json`)
```json
[
  {
    "id": "1",
    "video_url": "1.mp4",
    "video_introduction": "Video description",
    "image": ["/path/to/frame1.jpg", "/path/to/frame2.jpg"],
    "all_transcription": "Transcribed audio content"
  }
]
```

### 2. Video Descriptions (`temp/video_descriptions.json`)
```json
[
  {
    "id": "1",
    "video_description": "Detailed video description generated by GPT-4",
    "label": "Comedy Skit",
    "classification_reason": "Classification explanation"
  }
]
```

### 3. Generated Comments (`results/generated_comments.json`)
```json
[
  {
    "id": "1",
    "generated_comment": "Generated comment based on video content",
    "comment_type": "Plain Humor"
  }
]
```

### 4. Classified Comments (`results/classified_comments/`)
Comments grouped by labels into separate JSON files:
- `Plain Humor.json`
- `Meme Application.json`
- `Narrative Echo.json`
- etc.

### 5. Classified Videos (`results/classified_videos/`)
Videos grouped by categories into separate JSON files:
- `Comedy Skit.json`
- `Funny Everyday Moments.json`
- `Animal Comedy.json`
- etc.

### 6. Evaluation Results (`results/evaluation_results.csv`)
```csv
file,num_comments,length_score,avg_relevance,avg_naturalness,total_score
generated_comments.json,100,18.5,7.2,12.8,38.5
```

## Advanced Usage

### Custom Whisper Models

Choose different Whisper models for transcription accuracy vs speed:

```json
{
  "preprocessing": {
    "whisper_model": "tiny"    // Fast, less accurate
    "whisper_model": "base"    // Balanced (default)
    "whisper_model": "small"   // Better accuracy
    "whisper_model": "medium"  // High accuracy
    "whisper_model": "large"   // Best accuracy, slower
  }
}
```

### Highlight Detection Parameters

Adjust audio/visual highlight detection:

```json
{
  "preprocessing": {
    "fps": 1,              // Normal frame rate
    "highlight_fps": 15,   // Frame rate for highlights
    "tempo_threshold": 1.2,
    "energy_threshold": 0.7,
    "highlight_window": 3.0
  }
}
```

### Comment Generation Options

Configure comment generation behavior:

```json
{
  "comment_generation": {
    "valid_comment_types": [
      "Plain Humor",
      "Meme Application", 
      "Narrative Echo",
      "Emotional Resonance"
    ],
    "save_hot_meme": true,
    "max_workers": 8
  }
}
```

## Troubleshooting

### Common Issues

1. **FFmpeg not found**
   - Install FFmpeg and ensure it's in your PATH
   - Test with: `ffmpeg -version`

2. **OpenAI API errors**
   - Check your API key is valid
   - Ensure you have sufficient credits
   - Check rate limits

3. **Video download failures**
   - Some videos may have region restrictions
   - Check video URL accessibility
   - Ensure stable internet connection

4. **Memory issues with large videos**
   - Reduce `highlight_fps` and `fps` values
   - Use smaller Whisper models
   - Process videos in smaller batches

### Debug Mode

Enable detailed logging:

```bash
export PYTHONPATH=$PYTHONPATH:.
python main_pipeline.py --config config.json --verbose
```

### Performance Optimization

- Use GPU for Whisper transcription (install torch with CUDA)
- Reduce frame extraction rates for faster processing
- Use smaller GPT models for testing
- Adjust `max_workers` for comment generation

## API Keys and Costs

### OpenAI API Usage

- **GPT-4o**: 1.Used for video description generation (~$0.01-0.03 per video)
              2.Used for comment generation (~$0.001-0.005 per comment)

### Optional APIs

- **YouTube Data API**: For enhanced YouTube video metadata
- **Web scraping**: For meme definitions and context

## Experimental Environment

### Hardware Requirements

**Minimum Configuration:**
- CPU: Intel i5-8400 / AMD Ryzen 5 2600 or equivalent
- RAM: 8GB (16GB recommended for large video processing)
- Storage: 50GB free space (for temporary video files and frame extraction)
- Network: Stable internet connection for video downloading and API calls

**Recommended Configuration:**
- CPU: Intel i7-10700K / AMD Ryzen 7 3700X or higher
- RAM: 16GB or more
- GPU: NVIDIA GTX 1060 6GB or higher (optional, for Whisper GPU acceleration)
- Storage: 100GB+ SSD for faster I/O operations
- Network: High-speed broadband for efficient video downloading

### Software Environment

**Operating System:**
- Ubuntu 20.04+ / CentOS 8+ (recommended)
- macOS 10.15+ 
- Windows 10/11 (with WSL2 recommended for better compatibility)

**Python Environment:**
- Python 3.8.0 - 3.11.x (Python 3.9+ recommended)
- pip 21.0+
- Virtual environment (venv/conda) recommended

**Required System Dependencies:**
- FFmpeg 4.3+
- Git 2.25+
- curl/wget for downloading

### Testing Environment Specifications

Our experiments were conducted on the following configurations:

**Configuration A (Primary Development - Author's Setup):**
- OS: Windows 11
- CPU: AMD Ryzen 9 7945HX with Radeon Graphics (2.50 GHz base, 16 cores, 32 threads)
- RAM: 32GB DDR5
- GPU: NVIDIA RTX 4080 Laptop (12GB VRAM)
- Storage: NVMe SSD
- Python: 3.9+
- Status: ✅ Fully tested and optimized

**Configuration B (Alternative Testing):**
- OS: macOS (Latest)
- CPU: Apple M4 chip
- RAM: Unified memory architecture
- GPU: M4 integrated GPU
- Storage: SSD
- Python: 3.9+
- Status: ✅ Tested and compatible

### Performance Benchmarks

**Video Processing Speed (per video):**

**Windows 11 + RTX 4080 Laptop Setup:**
- Frame extraction: 3-8 seconds (significantly faster with high-end GPU)
- Audio transcription: 5-15 seconds (Whisper with GPU acceleration)
- Description generation: 20-45 seconds (depends on frame count and API response time)
- Comment generation: 3-8 seconds per comment

**macOS + M4 Setup:**
- Frame extraction: 4-10 seconds (efficient ARM processing)
- Audio transcription: 8-20 seconds (CPU-based processing, still fast)
- Description generation: 25-50 seconds (depends on frame count and API response time)
- Comment generation: 4-10 seconds per comment

**Resource Usage:**
- **Windows Setup**: Peak memory 4-12GB, GPU utilization 60-90% during transcription
- **macOS Setup**: Peak memory 3-8GB, efficient unified memory usage

### API Dependencies

**Required APIs:**
- OpenAI API (GPT-4, GPT-4 Vision)
  - Rate limits: 10,000 requests/day (varies by plan)
  - Cost: ~$0.01-0.05 per video (including description and comment generation)

**Optional APIs:**
- YouTube Data API v3 (for enhanced metadata)
- Douyin/TikTok unofficial APIs (for video access)

### Browser Dependencies (for web scraping)

**Playwright:**
- Chromium browser (auto-installed)
- Required for video URL processing and meme searching

**Optional:**
- Chrome/Chromium (for DrissionPage if using comment dataset creation)

### Tested Configurations

| OS | CPU | GPU | RAM | Status | Notes |
|---|---|---|---|---|---|
| Windows 11 | AMD Ryzen 9 7945HX | RTX 4080 Laptop | 32GB | ✅ Fully tested | Author's primary setup, optimal performance |
| macOS (Latest) | Apple M4 | M4 integrated | Unified | ✅ Tested | Excellent compatibility and performance |

**Note**: These are the only configurations that have been directly tested by the authors. Other configurations may work but are not verified.

### Network Requirements

**Bandwidth:**
- Minimum: 10 Mbps (for video downloads)
- Recommended: 50+ Mbps (for efficient processing)

**Firewall/Proxy:**
- Allow outbound HTTPS (443) for API calls
- Allow access to video platforms (douyin.com, youtube.com)
- OpenAI API endpoints (api.openai.com)


If you're interested in automatic evaluation, we provide sample scripts in the evaluation folder that can faithfully reproduce the results reported in the paper. Simply run the two Python files in that folder to replicate the evaluation process.