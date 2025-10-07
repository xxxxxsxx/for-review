"""
This script orchestrates the complete video processing pipeline:
1. Video preprocessing (download, frame extraction, transcription)
2. Video description generation and classification
3. Video comment generation
"""

import os
import sys
import json
import time
import argparse
import subprocess
import asyncio
from pathlib import Path
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class VideoPipelineConfig:
    """Configuration class for the video processing pipeline"""
    
    def __init__(self, config_file=None):
        self.config = self._load_default_config()
        if config_file and os.path.exists(config_file):
            self._load_config_file(config_file)
    
    def _load_default_config(self):
        """Load default configuration"""
        return {
            # Input/Output paths
            "input_json": "data/input_videos.json",
            "output_dir": "results",
            "temp_dir": "temp",
            
            # Stage 1: Data preprocessing
            "preprocessing": {
                "download_dir": "temp/downloads",
                "frames_output_dir": "temp/frames",
                "frames_output_json": "temp/frames_and_transcription.json",
                "fps": 0.5,
                "highlight_fps": 10,
                "whisper_model": "base"
            },
            
            # Stage 2: Video description generation
            "description": {
                "image_folder": "temp/frames",
                "chinese_reference": "dataset/sample/douyin_video_sample.json",
                "english_reference": "dataset/sample/youtube_video_sample.json",
                "output_json": "temp/video_descriptions.json",
                "frame_interval": 3,
                "openai_api_key": "", # Set your OpenAI API key here
                "model": "gpt-4o"
            },
            
            # Stage 3: Comment generation
            "comment_generation": {
                "input_file": "temp/video_descriptions.json",
                "comment_labels_file": "data/comment_labels.json",
                "output_file": "results/generated_comments.json",
                "comment_samples_folder": "sample/comment_samples/",# Choose Douyin or YouTube comment samples
                "video_samples_folder": "sample/video_samples/",# Choose Douyin or YouTube video samples
                "hot_memes_folder": "resources/hot_memes/",
                "openai_api_key": "", # Set your OpenAI API key here
                "model": "gpt-4o",
                "max_workers": 8 # Number of parallel workers for comment generation
            },
            
            # Pipeline options
            "pipeline": {
                "skip_preprocessing": False,
                "skip_description": False,
                "skip_comments": False,
                "cleanup_temp": True,
                "save_intermediate": True
            }
        }
    
    def _load_config_file(self, config_file):
        """Load configuration from JSON file"""
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                file_config = json.load(f)
            self._deep_update(self.config, file_config)
            logger.info(f"Configuration loaded from {config_file}")
        except Exception as e:
            logger.warning(f"Failed to load config file {config_file}: {e}")
    
    def _deep_update(self, base_dict, update_dict):
        """Recursively update nested dictionary"""
        for key, value in update_dict.items():
            if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                self._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value
    
    def get(self, section, key=None):
        """Get configuration value"""
        if key is None:
            return self.config.get(section, {})
        return self.config.get(section, {}).get(key)
    
    def set(self, section, key, value):
        """Set configuration value"""
        if section not in self.config:
            self.config[section] = {}
        self.config[section][key] = value
    
    def save_config(self, output_path):
        """Save current configuration to file"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False)

class VideoPipeline:
    """Main video processing pipeline class"""
    
    def __init__(self, config: VideoPipelineConfig):
        self.config = config
        self.start_time = time.time()
        self._create_directories()
    
    def _create_directories(self):
        """Create necessary directories"""
        dirs_to_create = [
            self.config.get("output_dir"),
            self.config.get("temp_dir"),
            self.config.get("preprocessing", "download_dir"),
            self.config.get("preprocessing", "frames_output_dir"),
            os.path.dirname(self.config.get("description", "output_json")),
            os.path.dirname(self.config.get("comment_generation", "output_file"))
        ]
        
        for dir_path in dirs_to_create:
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)
    
    def _validate_requirements(self):
        """Validate that all required files and configurations are present"""
        logger.info("Validating pipeline requirements...")
        
        # Check input files
        required_files = [
            self.config.get("input_json"),
        ]
        
        # Check optional reference files for description generation
        if not self.config.get("pipeline", "skip_description"):
            optional_files = [
                self.config.get("description", "chinese_reference"),
                self.config.get("description", "english_reference")
            ]
            for file_path in optional_files:
                if file_path and not os.path.exists(file_path):
                    logger.warning(f"Optional reference file not found: {file_path}")
        
        # Check required files
        for file_path in required_files:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Required file not found: {file_path}")
        
        # Check API keys
        if not self.config.get("pipeline", "skip_description"):
            api_key = self.config.get("description", "openai_api_key")
            if not api_key:
                raise ValueError("OpenAI API key is required for description generation")
        
        if not self.config.get("pipeline", "skip_comments"):
            api_key = self.config.get("comment_generation", "openai_api_key")
            if not api_key:
                raise ValueError("OpenAI API key is required for comment generation")
        
        logger.info("Requirements validation completed successfully")
    
    async def run_preprocessing(self):
        """Run the data preprocessing stage"""
        if self.config.get("pipeline", "skip_preprocessing"):
            logger.info("Skipping preprocessing stage (skip_preprocessing=True)")
            return
        
        logger.info("=" * 60)
        logger.info("STAGE 1: VIDEO PREPROCESSING")
        logger.info("=" * 60)
        
        # Update preprocessing script configuration
        preprocessing_config = {
            "INPUT_JSON": self.config.get("input_json"),
            "FRAMES_OUTPUT_JSON": self.config.get("preprocessing", "frames_output_json"),
            "DOWNLOAD_DIR": self.config.get("preprocessing", "download_dir"),
            "OUTPUT_FOLDER": self.config.get("preprocessing", "frames_output_dir"),
            "FPS": self.config.get("preprocessing", "fps"),
            "HIGHLIGHT_FPS": self.config.get("preprocessing", "highlight_fps"),
            "WHISPER_MODEL_NAME": self.config.get("preprocessing", "whisper_model")
        }
        
        # Import and configure preprocessing module
        try:
            # Dynamically update the preprocessing module configuration
            import data_preprocessing
            for key, value in preprocessing_config.items():
                setattr(data_preprocessing, key, value)
            
            # Run preprocessing
            await data_preprocessing.main()
            logger.info("✅ Preprocessing stage completed successfully")
            
        except Exception as e:
            logger.error(f"❌ Preprocessing stage failed: {e}")
            raise
    
    def run_description_generation(self):
        """Run the video description generation and classification stage"""
        if self.config.get("pipeline", "skip_description"):
            logger.info("Skipping description generation stage (skip_description=True)")
            return
        
        logger.info("=" * 60)
        logger.info("STAGE 2: VIDEO DESCRIPTION GENERATION")
        logger.info("=" * 60)
        
        # Update description script configuration
        description_config = {
            "API_KEY": self.config.get("description", "openai_api_key"),
            "MODEL": self.config.get("description", "model"),
            "IMAGE_FOLDER": self.config.get("description", "image_folder"),
            "INPUT_JSON_PATH": self.config.get("preprocessing", "frames_output_json"),
            "CHINESE_REFERENCE_PATH": self.config.get("description", "chinese_reference"),
            "ENGLISH_REFERENCE_PATH": self.config.get("description", "english_reference"),
            "OUTPUT_JSON_PATH": self.config.get("description", "output_json"),
            "FRAME_INTERVAL": self.config.get("description", "frame_interval")
        }
        
        try:
            # Import and configure description module
            import video_to_text
            for key, value in description_config.items():
                setattr(video_to_text, key, value)
            
            # Run description generation
            video_to_text.process_videos()
            logger.info("✅ Description generation stage completed successfully")
            
        except Exception as e:
            logger.error(f"❌ Description generation stage failed: {e}")
            raise
    
    def run_comment_generation(self):
        """Run the comment generation stage"""
        if self.config.get("pipeline", "skip_comments"):
            logger.info("Skipping comment generation stage (skip_comments=True)")
            return
        
        logger.info("=" * 60)
        logger.info("STAGE 3: COMMENT GENERATION")
        logger.info("=" * 60)
        
        # Update comment generation script configuration
        comment_config = {
            "input_video_file": self.config.get("description", "output_json"),
            "comment_label_file": self.config.get("comment_generation", "comment_labels_file"),
            "output_comment_file": self.config.get("comment_generation", "output_file"),
            "comment_sample_folder": self.config.get("comment_generation", "comment_samples_folder"),
            "video_sample_folder": self.config.get("comment_generation", "video_samples_folder"),
            "hot_meme_folder": self.config.get("comment_generation", "hot_memes_folder"),
            "chat_model": self.config.get("comment_generation", "model"),
            "max_workers": self.config.get("comment_generation", "max_workers")
        }
        
        try:
            # Import and configure comment generation module
            import Video_comment_generation
            
            # Update the config dictionary in the module
            for key, value in comment_config.items():
                Video_comment_generation.config[key] = value
            
            # Set OpenAI API key
            Video_comment_generation.client.api_key = self.config.get("comment_generation", "openai_api_key")
            
            # Run comment generation
            Video_comment_generation.process_videos()
            logger.info("✅ Comment generation stage completed successfully")
            
        except Exception as e:
            logger.error(f"❌ Comment generation stage failed: {e}")
            raise
    
    def cleanup_temporary_files(self):
        """Clean up temporary files if configured to do so"""
        if not self.config.get("pipeline", "cleanup_temp"):
            logger.info("Skipping cleanup (cleanup_temp=False)")
            return
        
        logger.info("🧹 Cleaning up temporary files...")
        try:
            import shutil
            temp_dir = self.config.get("temp_dir")
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
                logger.info(f"✅ Temporary directory {temp_dir} cleaned up")
        except Exception as e:
            logger.warning(f"⚠️ Failed to clean up temporary files: {e}")
    
    def save_pipeline_summary(self):
        """Save a summary of the pipeline execution"""
        end_time = time.time()
        duration = end_time - self.start_time
        
        summary = {
            "pipeline_execution": {
                "start_time": datetime.fromtimestamp(self.start_time).isoformat(),
                "end_time": datetime.fromtimestamp(end_time).isoformat(),
                "duration_seconds": duration,
                "duration_formatted": f"{int(duration // 3600):02d}:{int((duration % 3600) // 60):02d}:{int(duration % 60):02d}"
            },
            "configuration": self.config.config,
            "output_files": {
                "frames_and_transcription": self.config.get("preprocessing", "frames_output_json"),
                "video_descriptions": self.config.get("description", "output_json"),
                "generated_comments": self.config.get("comment_generation", "output_file")
            }
        }
        
        summary_path = os.path.join(self.config.get("output_dir"), "pipeline_summary.json")
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        logger.info(f"📋 Pipeline summary saved to: {summary_path}")
        logger.info(f"⏱️ Total execution time: {summary['pipeline_execution']['duration_formatted']}")
    
    async def run(self):
        """Run the complete pipeline"""
        try:
            logger.info("🚀 Starting Video Processing Pipeline")
            logger.info(f"⏰ Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Validate requirements
            self._validate_requirements()
            
            # Stage 1: Preprocessing
            await self.run_preprocessing()
            
            # Stage 2: Description Generation
            self.run_description_generation()
            
            # Stage 3: Comment Generation
            self.run_comment_generation()
            
            # Save summary and cleanup
            self.save_pipeline_summary()
            self.cleanup_temporary_files()
            
            logger.info("🎉 Video Processing Pipeline completed successfully!")
            
        except Exception as e:
            logger.error(f"💥 Pipeline failed: {e}")
            raise

def create_sample_config():
    """Create a sample configuration file"""
    config = VideoPipelineConfig()
    config.save_config("config_sample.json")
    print("📝 Sample configuration file created: config_sample.json")
    print("Please edit the configuration file with your settings before running the pipeline.")

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Video Processing Pipeline - Complete video analysis workflow",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main_pipeline.py                          # Run with default config
  python main_pipeline.py -c config.json          # Run with custom config
  python main_pipeline.py --create-config         # Create sample config file
  python main_pipeline.py --skip-preprocessing    # Skip preprocessing stage
  python main_pipeline.py --skip-description      # Skip description generation
  python main_pipeline.py --skip-comments         # Skip comment generation
        """
    )
    
    parser.add_argument(
        "-c", "--config",
        help="Path to configuration JSON file"
    )
    
    parser.add_argument(
        "--create-config",
        action="store_true",
        help="Create a sample configuration file and exit"
    )
    
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Skip the preprocessing stage"
    )
    
    parser.add_argument(
        "--skip-description",
        action="store_true",
        help="Skip the description generation stage"
    )
    
    parser.add_argument(
        "--skip-comments",
        action="store_true",
        help="Skip the comment generation stage"
    )
    
    parser.add_argument(
        "--no-cleanup",
        action="store_true",
        help="Skip cleanup of temporary files"
    )
    
    parser.add_argument(
        "--api-key",
        help="OpenAI API key (overrides config file)"
    )
    
    args = parser.parse_args()
    
    # Create sample config and exit
    if args.create_config:
        create_sample_config()
        return
    
    # Load configuration
    config = VideoPipelineConfig(args.config)
    
    # Apply command line overrides
    if args.skip_preprocessing:
        config.set("pipeline", "skip_preprocessing", True)
    
    if args.skip_description:
        config.set("pipeline", "skip_description", True)
    
    if args.skip_comments:
        config.set("pipeline", "skip_comments", True)
    
    if args.no_cleanup:
        config.set("pipeline", "cleanup_temp", False)
    
    if args.api_key:
        config.set("description", "openai_api_key", args.api_key)
        config.set("comment_generation", "openai_api_key", args.api_key)
    
    # Create and run pipeline
    pipeline = VideoPipeline(config)
    
    try:
        asyncio.run(pipeline.run())
    except KeyboardInterrupt:
        logger.info("🛑 Pipeline interrupted by user")
    except Exception as e:
        logger.error(f"💥 Pipeline execution failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()