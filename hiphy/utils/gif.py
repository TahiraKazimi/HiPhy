# videos_to_gifs.py
import os
import argparse
import subprocess
from pathlib import Path
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description='Convert videos to GIFs')
    parser.add_argument('--input_dir', type=str, required=True, help='Directory containing videos')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory (default: input_dir/gifs)')
    parser.add_argument('--fps', type=int, default=10, help='Frames per second (default: 10)')
    parser.add_argument('--width', type=int, default=480, help='Output width in pixels (default: 480, -1 for original)')
    parser.add_argument('--quality', type=str, default='medium', choices=['low', 'medium', 'high'], help='Quality preset')
    parser.add_argument('--max_duration', type=float, default=None, help='Max duration in seconds (default: full video)')
    parser.add_argument('--start_time', type=float, default=0, help='Start time in seconds (default: 0)')
    parser.add_argument('--video_extensions', nargs='+', default=['mp4', 'avi', 'mov', 'mkv', 'webm'], help='Video file extensions to process')
    return parser.parse_args()

def get_quality_settings(quality):
    """Get FFmpeg quality settings"""
    settings = {
        'low': {'colors': 128, 'dither': 'bayer:bayer_scale=5'},
        'medium': {'colors': 256, 'dither': 'bayer:bayer_scale=3'},
        'high': {'colors': 256, 'dither': 'sierra2_4a'},
    }
    return settings[quality]

def convert_video_to_gif(video_path, output_path, fps=10, width=480, quality='medium', 
                         max_duration=None, start_time=0):
    """
    Convert video to GIF using FFmpeg
    
    Args:
        video_path: Path to input video
        output_path: Path to output GIF
        fps: Frames per second
        width: Output width (-1 for original size)
        quality: Quality preset ('low', 'medium', 'high')
        max_duration: Maximum duration in seconds (None for full video)
        start_time: Start time in seconds
    """
    quality_settings = get_quality_settings(quality)
    
    # Build FFmpeg command
    cmd = ['ffmpeg', '-y']  # -y to overwrite output file
    
    # Input options
    if start_time > 0:
        cmd.extend(['-ss', str(start_time)])
    
    cmd.extend(['-i', video_path])
    
    # Duration limit
    if max_duration:
        cmd.extend(['-t', str(max_duration)])
    
    # Filter for palette generation and application
    if width > 0:
        scale_filter = f'scale={width}:-1:flags=lanczos'
    else:
        scale_filter = 'scale=iw:ih:flags=lanczos'
    
    # Two-pass approach for better quality
    palette_path = output_path.replace('.gif', '_palette.png')
    
    # Generate palette
    palette_cmd = cmd + [
        '-vf', f'{scale_filter},fps={fps},palettegen=max_colors={quality_settings["colors"]}',
        palette_path
    ]
    
    # Generate GIF with palette
    gif_cmd = cmd + [
        '-i', palette_path,
        '-lavfi', f'{scale_filter},fps={fps}[x];[x][1:v]paletteuse=dither={quality_settings["dither"]}',
        output_path
    ]
    
    try:
        # Step 1: Generate palette
        subprocess.run(palette_cmd, check=True, capture_output=True)
        
        # Step 2: Generate GIF
        subprocess.run(gif_cmd, check=True, capture_output=True)
        
        # Clean up palette file
        if os.path.exists(palette_path):
            os.remove(palette_path)
        
        return True, None
    
    except subprocess.CalledProcessError as e:
        error_msg = e.stderr.decode('utf-8') if e.stderr else str(e)
        return False, error_msg
    except Exception as e:
        return False, str(e)

def main():
    args = parse_args()
    
    # Setup directories
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    
    output_dir = Path(args.output_dir) if args.output_dir else input_dir / 'gifs'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("VIDEO TO GIF CONVERTER")
    print("="*80)
    print(f"Input directory:  {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Settings: {args.fps}fps, {args.width}px width, {args.quality} quality")
    print("="*80)
    
    # Find all video files
    video_files = []
    for ext in args.video_extensions:
        video_files.extend(input_dir.glob(f'*.{ext}'))
        video_files.extend(input_dir.glob(f'*.{ext.upper()}'))
    
    video_files = sorted(list(set(video_files)))
    
    if len(video_files) == 0:
        print(f"No video files found in {input_dir}")
        print(f"Looking for extensions: {args.video_extensions}")
        return
    
    print(f"\nFound {len(video_files)} videos\n")
    
    # Convert videos
    successful = 0
    failed = 0
    
    for video_path in tqdm(video_files, desc="Converting"):
        filename = video_path.stem
        output_path = output_dir / f"{filename}.gif"
        
        success, error = convert_video_to_gif(
            str(video_path),
            str(output_path),
            fps=args.fps,
            width=args.width,
            quality=args.quality,
            max_duration=args.max_duration,
            start_time=args.start_time
        )
        
        if success:
            successful += 1
            # Get file sizes
            input_size = video_path.stat().st_size / (1024**2)  # MB
            output_size = output_path.stat().st_size / (1024**2)  # MB
            tqdm.write(f"✓ {filename}: {input_size:.1f}MB → {output_size:.1f}MB")
        else:
            failed += 1
            tqdm.write(f"✗ {filename}: {error}")
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Total videos:  {len(video_files)}")
    print(f"Successful:    {successful}")
    print(f"Failed:        {failed}")
    print(f"Output folder: {output_dir}")
    print("="*80)

if __name__ == "__main__":
    main()