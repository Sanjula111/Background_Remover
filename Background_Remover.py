"""
Advanced Background Removal Tool
Supports multiple methods with fine detail preservation
"""

import os
import sys
from pathlib import Path

# Method 1: Using rembg (Recommended - Best quality)
def remove_background_rembg(input_path, output_path):
    """
    Uses rembg library with U2-Net model for high-quality removal
    Install: pip install rembg pillow
    """
    try:
        from rembg import remove
        from PIL import Image
        
        print(f"Processing {input_path} with rembg...")
        
        # Open input image
        input_img = Image.open(input_path)
        
        # Remove background
        output_img = remove(input_img)
        
        # Save as PNG with transparency
        output_img.save(output_path, 'PNG')
        print(f"✓ Saved to {output_path}")
        return True
        
    except ImportError:
        print("Error: rembg not installed. Run: pip install rembg pillow")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False


# Method 2: Using rembg with advanced options
def remove_background_advanced(input_path, output_path, model='u2net', alpha_matting=True):
    """
    Advanced removal with model selection and alpha matting
    Models: u2net, u2netp, u2net_human_seg, u2net_cloth_seg, silueta
    Install: pip install rembg[gpu] pillow (for GPU support)
    """
    try:
        from rembg import remove, new_session
        from PIL import Image
        
        print(f"Processing with model: {model}")
        
        # Create session with specific model
        session = new_session(model)
        
        # Open input
        input_img = Image.open(input_path)
        
        # Remove background with options
        output_img = remove(
            input_img,
            session=session,
            alpha_matting=alpha_matting,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10
        )
        
        output_img.save(output_path, 'PNG')
        print(f"✓ Saved to {output_path}")
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        return False


# Method 3: Batch processing
def batch_remove_background(input_folder, output_folder, method='rembg'):
    """
    Process all images in a folder
    """
    from rembg import remove
    from PIL import Image
    
    # Create output folder if it doesn't exist
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Supported formats
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
    
    # Get all image files
    image_files = []
    for ext in extensions:
        image_files.extend(Path(input_folder).glob(f'*{ext}'))
        image_files.extend(Path(input_folder).glob(f'*{ext.upper()}'))
    
    total = len(image_files)
    print(f"Found {total} images to process...")
    
    for idx, img_path in enumerate(image_files, 1):
        try:
            print(f"[{idx}/{total}] Processing {img_path.name}...")
            
            input_img = Image.open(img_path)
            output_img = remove(input_img)
            
            # Save with same name but PNG extension
            output_path = Path(output_folder) / f"{img_path.stem}_nobg.png"
            output_img.save(output_path, 'PNG')
            
            print(f"  ✓ Saved to {output_path}")
            
        except Exception as e:
            print(f"  ✗ Failed: {e}")
    
    print(f"\n✓ Batch processing complete!")


# Method 4: Using remove.bg API (Requires API key)
def remove_background_api(input_path, output_path, api_key):
    """
    Uses remove.bg API for professional results
    Get free API key: https://remove.bg/api
    Install: pip install requests pillow
    """
    try:
        import requests
        
        print(f"Processing with remove.bg API...")
        
        response = requests.post(
            'https://api.remove.bg/v1.0/removebg',
            files={'image_file': open(input_path, 'rb')},
            data={'size': 'auto'},
            headers={'X-Api-Key': api_key},
        )
        
        if response.status_code == requests.codes.ok:
            with open(output_path, 'wb') as out:
                out.write(response.content)
            print(f"✓ Saved to {output_path}")
            return True
        else:
            print(f"Error: {response.status_code} - {response.text}")
            return False
            
    except Exception as e:
        print(f"Error: {e}")
        return False


# Method 5: OpenCV-based (Basic method)
def remove_background_opencv(input_path, output_path):
    """
    Basic removal using OpenCV and GrabCut algorithm
    Install: pip install opencv-python numpy pillow
    """
    try:
        import cv2
        import numpy as np
        from PIL import Image
        
        print(f"Processing with OpenCV GrabCut...")
        
        # Read image
        img = cv2.imread(input_path)
        
        # Create mask
        mask = np.zeros(img.shape[:2], np.uint8)
        
        # GrabCut rectangles (assuming subject is centered)
        height, width = img.shape[:2]
        rect = (int(width*0.05), int(height*0.05), 
                int(width*0.9), int(height*0.9))
        
        # Initialize background and foreground models
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        # Apply GrabCut
        cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        
        # Modify mask
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        
        # Apply mask
        img_rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        img_rgba[:, :, 3] = mask2 * 255
        
        # Save
        cv2.imwrite(output_path, img_rgba)
        print(f"✓ Saved to {output_path}")
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        return False


# Utility: Add custom background
def add_background(foreground_path, background_path, output_path):
    """
    Composite foreground with transparent background onto new background
    """
    try:
        from PIL import Image
        
        # Open images
        fg = Image.open(foreground_path).convert('RGBA')
        bg = Image.open(background_path).convert('RGBA')
        
        # Resize background to match foreground
        bg = bg.resize(fg.size, Image.Resampling.LANCZOS)
        
        # Composite
        result = Image.alpha_composite(bg, fg)
        
        # Save
        result.save(output_path, 'PNG')
        print(f"✓ Composited image saved to {output_path}")
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        return False


# Main function
def main():
    """
    Main execution with command-line interface
    """
    print("=" * 60)
    print("Advanced Background Removal Tool")
    print("=" * 60)
    
    if len(sys.argv) < 2:
        print("\nUsage Examples:")
        print("  Single image:  python script.py input.jpg output.png")
        print("  Batch process: python script.py --batch input_folder output_folder")
        print("  Advanced:      python script.py input.jpg output.png --model u2net_human_seg")
        print("\nOr run interactively:")
        
        # Interactive mode
        mode = input("\nSelect mode:\n1. Single image\n2. Batch processing\nChoice (1/2): ")
        
        if mode == '1':
            input_path = input("Input image path: ").strip('"').strip("'")
            output_path = input("Output image path (default: output.png): ").strip('"').strip("'")
            if not output_path:
                output_path = "output.png"
            
            # Process
            remove_background_rembg(input_path, output_path)
            
        elif mode == '2':
            input_folder = input("Input folder path: ").strip('"').strip("'")
            output_folder = input("Output folder path: ").strip('"').strip("'")
            
            # Process batch
            batch_remove_background(input_folder, output_folder)
    else:
        # Command-line mode
        if sys.argv[1] == '--batch':
            if len(sys.argv) >= 4:
                batch_remove_background(sys.argv[2], sys.argv[3])
            else:
                print("Error: Batch mode requires input and output folders")
        else:
            input_path = sys.argv[1]
            output_path = sys.argv[2] if len(sys.argv) > 2 else "output.png"
            
            # Check for model parameter
            if '--model' in sys.argv:
                model_idx = sys.argv.index('--model')
                model = sys.argv[model_idx + 1] if len(sys.argv) > model_idx + 1 else 'u2net'
                remove_background_advanced(input_path, output_path, model=model)
            else:
                remove_background_rembg(input_path, output_path)


if __name__ == "__main__":
    main()