#!/usr/bin/env python3
"""Generate example images for the gallery and verify model is working"""
import os
import sys
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load model
encoder = VGGEncoder('vgg_normalised.pth').to(device)
decoder = Decoder().to(device)

model_path = 'experiment/trial4/decoder_4.pth'
if not os.path.exists(model_path):
    model_path = 'experiment/trial3/decoder_10.pth'

print(f"Loading model from: {model_path}")
decoder.load_state_dict(torch.load(model_path))
encoder.eval()
decoder.eval()

# Create example stylized images
os.makedirs('static/uploads', exist_ok=True)
os.makedirs('examples', exist_ok=True)

# Try several content+style combinations
pairs = [
    ('content_data/brad_pitt.jpg', 'style_data/sketch.png', 'static/uploads/example_brad_sketch.jpg'),
    ('content_data/avril.jpg', 'style_data/woman_with_hat_matisse.jpg', 'static/uploads/example_avril_matisse.jpg'),
    ('content_data/lenna.jpg', 'style_data/starry_night.jpg', 'static/uploads/example_lenna_vangogh.jpg'),
    ('content_data/sunset.jpg', 'style_data/mosaic.jpg', 'static/uploads/example_sunset_mosaic.jpg'),
    ('content_data/samurai.jpg', 'style_data/ukiyo_e.jpg', 'static/uploads/example_samurai_ukiyo.jpg'),
    ('content_data/cyberpunk_city.jpg', 'style_data/neon_cyberpunk.jpg', 'static/uploads/example_cyberpunk_neon.jpg'),
]

transform = transforms.Compose([
    transforms.Resize(512),
    transforms.ToTensor()
])

for content_path, style_path, output_path in pairs:
    if not os.path.exists(content_path) or not os.path.exists(style_path):
        print(f"  [SKIP] Missing files: {content_path} or {style_path}")
        continue

    try:
        content = Image.open(content_path).convert('RGB')
        style = Image.open(style_path).convert('RGB')

        content_t = transform(content).unsqueeze(0).to(device)
        style_t = transform(style).unsqueeze(0).to(device)

        with torch.no_grad():
            c_feats = encoder(content_t, is_test=True)
            s_feats = encoder(style_t, is_test=True)
            stylized_feats = adaptive_instance_normalization(c_feats, s_feats)
            result = decoder(stylized_feats)

        img = transforms.ToPILImage()(result.squeeze(0).cpu().clamp(0, 1))
        img.save(output_path, quality=90)
        print(f"  [OK] {output_path}")
    except Exception as e:
        print(f"  [ERR] {output_path}: {e}")

# Also copy example images to examples directory
examples_pairs = [
    ('content_data/brad_pitt.jpg', 'examples/content_brad_pitt.jpg'),
    ('content_data/avril.jpg', 'examples/content_avril.jpg'),
    ('content_data/lenna.jpg', 'examples/content_lenna.jpg'),
    ('style_data/sketch.png', 'examples/style_sketch.png'),
    ('style_data/woman_with_hat_matisse.jpg', 'examples/style_matisse.jpg'),
    ('style_data/starry_night.jpg', 'examples/style_starry_night.jpg'),
    ('style_data/mosaic.jpg', 'examples/style_mosaic.jpg'),
    ('style_data/ukiyo_e.jpg', 'examples/style_ukiyo.jpg'),
    ('style_data/neon_cyberpunk.jpg', 'examples/style_neon.jpg'),
]

for src, dst in examples_pairs:
    if os.path.exists(src):
        import shutil
        shutil.copy(src, dst)
        print(f"  [COPY] {dst}")

print("\nDone!")
