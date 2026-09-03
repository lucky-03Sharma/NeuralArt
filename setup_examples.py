#!/usr/bin/env python3
"""
Script to create demonstration examples for NeuralArt style transfer.
This creates working examples showing the content, style, and stylized output pairs.
"""

import os
import sys
import shutil
from PIL import Image
import torch
from torchvision import transforms

# Add the current directory to the path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization

def create_examples():
    print("=== Creating NeuralArt Examples ===\n")
    
    # Check if examples directory exists
    os.makedirs('examples', exist_ok=True)
    
    # Get available content and style images
    content_images = [f for f in os.listdir('content_data') 
                     if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    style_images = [f for f in os.listdir('style_data') 
                   if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    
    print(f"Found {len(content_images)} content images and {len(style_images)} style images")
    print()
    
    # Create demonstration pairs (3 pairs total)
    demo_pairs = [
        ('brad_pitt.jpg', 'sketch.png'),
        ('avril.jpg', 'woman_with_hat_matisse.jpg'),
        ('lenna.jpg', 'starry_night.jpg'),
    ]
    
    # Verify all required images exist
    missing_images = []
    for content_img, style_img in demo_pairs:
        if content_img not in content_images:
            missing_images.append(f'content_data/{content_img}')
        if style_img not in style_images:
            missing_images.append(f'style_data/{style_img}')
    
    if missing_images:
        print(f"⚠️  Warning: Some demo images not found: {missing_images}")
        print("Using available images instead...\n")
        
        # Use available images if some are missing
        if 'brad_pitt.jpg' in content_images:
            demo_pairs[0] = ('brad_pitt.jpg', 'sketch.png' if 'sketch.png' in style_images else 'woman_with_hat_matisse.jpg')
        if 'avril.jpg' in content_images:
            demo_pairs[1] = ('avril.jpg', 'starry_night.jpg' if 'starry_night.jpg' in style_images else 'sketch.png')
        if 'lenna.jpg' in content_images:
            demo_pairs[2] = ('lenna.jpg', 'picasso_seated_nude_hr.jpg' if 'picasso_seated_nude_hr.jpg' in style_images else 'sketch.png')
    
    # Create PyTorch device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Load the trained model
    try:
        print("Loading trained model...")
        encoder = VGGEncoder('vgg_normalised.pth').to(device)
        decoder = Decoder().to(device)
        
        # Load the decoder weights (handle Windows path separators)
        decoder_path = r'C:\\Users\\smile_3\\Desktop\\NeuralArt\\experiment\\trial3\\decoder_10.pth'
        # Also check Linux/Mac path
        if not os.path.exists(decoder_path.replace('\\', '/')):
            decoder_path = decoder_path.replace('\\', '/')
            
        decoder.load_state_dict(torch.load(decoder_path))
        encoder.eval()
        decoder.eval()
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"⚠️  Could not load model: {e}")
        print("Creating placeholder examples instead...\n")
        create_placeholder_examples(demo_pairs)
        return
    
    # Image transformation
    transform = transforms.Compose([
        transforms.Resize(512),
        transforms.ToTensor()
    ])
    
    # Create example pairs
    for i, (content_img, style_img) in enumerate(demo_pairs, 1):
        print(f"Creating example {i}: {content_img} + {style_img}")
        
        # Load and transform images
        try:
            content_image = Image.open(f'content_data/{content_img}').convert('RGB')
            style_image = Image.open(f'style_data/{style_img}').convert('RGB')
            
            # Apply style transfer
            content_tensor = transform(content_image).unsqueeze(0).to(device)
            style_tensor = transform(style_image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                stylized_tensor = style_transfer(
                    content_tensor, style_tensor, encoder, decoder, 1.0, device
                )
            
            # Convert back to PIL Image
            inverse_transform = transforms.Compose([
                transforms.ToPILImage()
            ])
            
            stylized_image = inverse_transform(stylized_tensor.squeeze(0))
            
            # Save the stylized image
            stylized_filename = f'stylized_example_{i}.jpg'
            stylized_image.save(f'examples/{stylized_filename}')
            print(f"  ✓ Created: examples/{stylized_filename}")
            
        except Exception as e:
            print(f"  ⚠️  Failed to create stylized image: {e}")
            # Create a placeholder image
            create_placeholder_image(f'examples/example_{i}_placeholder.jpg', 
                                    content_img, style_img)
    
    print("\n=== Example Creation Complete ===")
    print(f"Total example files created in 'examples/': {len(os.listdir('examples'))}")
    
    # Show example files
    print("\nExample files:")
    for file in sorted(os.listdir('examples')):
        size = os.path.getsize(os.path.join('examples', file))
        print(f"  - {file} ({size:,} bytes)")
    
    print("\n" + "="*60)
    print("USAGE INSTRUCTIONS:")
    print("="*60)
    print("1. Run the application:")
    print("   python app.py")
    print("\n2. Open your web browser:")
    print("   http://localhost:5000")
    print("\n3. Example demonstrations:")
    print("   - Go to the 'Examples' section on the page")
    print("   - Each example shows: Content + Style → Stylized Output")
    print("   - You can download the stylized results")
    print("\n4. Custom style transfer:")
    print("   - Upload any content image and style image")
    print("   - Adjust the style strength slider")
    print("   - Click 'Transfer Style' to generate artwork")
    print("="*60)

def create_placeholder_examples(demo_pairs):
    """Create placeholder examples when model is not available"""
    print("Creating placeholder examples...")
    
    for i, (content_img, style_img) in enumerate(demo_pairs, 1):
        # Create content image placeholder
        content_placeholder = Image.new('RGB', (512, 512), color=(30, 41, 59))
        from PIL import ImageDraw
        draw = ImageDraw.Draw(content_placeholder)
        draw.text((50, 240), f'{content_img}', fill=(129, 140, 248))
        draw.text((50, 270), '(Content Image)', fill=(100, 116, 139))
        content_placeholder.save(f'examples/{content_img}')
        print(f"  ✓ Created placeholder: examples/{content_img}")
        
        # Create style image placeholder
        style_placeholder = Image.new('RGB', (512, 512), color=(15, 23, 42))
        draw = ImageDraw.Draw(style_placeholder)
        draw.text((50, 240), f'{style_img}', fill=(168, 85, 247))
        draw.text((50, 270), '(Style Image)', fill=(139, 92, 246))
        style_placeholder.save(f'examples/{style_img}')
        print(f"  ✓ Created placeholder: examples/{style_img}")
        
        # Create stylized output placeholder
        stylized_placeholder = Image.new('RGB', (512, 512), color=(20, 35, 60))
        draw = ImageDraw.Draw(stylized_placeholder)
        draw.text((50, 240), f'stylized_example_{i}.jpg', fill=(129, 140, 248))
        draw.text((50, 270), '(Stylized Output)', fill=(100, 116, 139))
        stylized_placeholder.save(f'examples/stylized_example_{i}.jpg')
        print(f"  ✓ Created placeholder: examples/stylized_example_{i}.jpg")
    
    print("\n⚠️  Note: These are placeholder images.")
    print("   For full functionality, please run the model training.")

def create_placeholder_image(filepath, content_name, style_name):
    """Create a single placeholder image"""
    from PIL import Image, ImageDraw
    
    image = Image.new('RGB', (512, 512), color=(30, 41, 59))
    draw = ImageDraw.Draw(image)
    draw.text((50, 230), f'{content_name} + {style_name}', fill=(129, 140, 248), anchor='mm')
    draw.text((50, 260), '→ Style Transfer Result', fill=(129, 140, 248), anchor='mm')
    image.save(filepath)
    print(f"  ✓ Created placeholder: {filepath}")

if __name__ == '__main__':
    create_examples()
