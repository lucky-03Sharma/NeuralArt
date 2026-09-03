#!/usr/bin/env python3
"""Download more content and style images for NeuralArt"""
import os
import requests
from PIL import Image
from io import BytesIO
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Additional content images
content_urls = {
    'sunset.jpg': 'https://images.unsplash.com/photo-1495616811223-4d98c6e9c869?w=512&h=512&fit=crop',
    'autumn_leaves.jpg': 'https://images.unsplash.com/photo-1507371341162-763b5e419408?w=512&h=512&fit=crop',
    'winter_snow.jpg': 'https://images.unsplash.com/photo-1483921020237-2ff51e8e4b22?w=512&h=512&fit=crop',
    'space_galaxy.jpg': 'https://images.unsplash.com/photo-1462331940025-496dfbfc7564?w=512&h=512&fit=crop',
    'cyberpunk_city.jpg': 'https://images.unsplash.com/photo-1519501025264-65ba15a82390?w=512&h=512&fit=crop',
    'samurai.jpg': 'https://images.unsplash.com/photo-1580554530778-ca36943938b2?w=512&h=512&fit=crop',
    'tiger.jpg': 'https://images.unsplash.com/photo-1561731216-c3a4d99437d5?w=512&h=512&fit=crop',
    'anime_girl.jpg': 'https://images.unsplash.com/photo-1578632767115-351597cf2477?w=512&h=512&fit=crop',
    'vintage_car.jpg': 'https://images.unsplash.com/photo-1503376780353-7e6692767b70?w=512&h=512&fit=crop',
    'waterfall.jpg': 'https://images.unsplash.com/photo-1432405972618-c60b0225b8f9?w=512&h=512&fit=crop',
    'cafe.jpg': 'https://images.unsplash.com/photo-1453614512568-c4024d13c247?w=512&h=512&fit=crop',
    'desert.jpg': 'https://images.unsplash.com/photo-1509316785289-025f5b846b35?w=512&h=512&fit=crop',
}

# Additional style images (artistic styles)
style_urls = {
    'mosaic.jpg': 'https://images.unsplash.com/photo-1518998053901-5348d3961a04?w=512&h=512&fit=crop',
    'neon_cyberpunk.jpg': 'https://images.unsplash.com/photo-1555685812-4b943f1cb0eb?w=512&h=512&fit=crop',
    'ink_wash.jpg': 'https://images.unsplash.com/photo-1578321272176-b7bbc0679853?w=512&h=512&fit=crop',
    'blueprint.jpg': 'https://images.unsplash.com/photo-1581094794329-c8112a89af12?w=512&h=512&fit=crop',
    'fractal.jpg': 'https://images.unsplash.com/photo-1557672172-298e090bd0f1?w=512&h=512&fit=crop',
    'graffiti.jpg': 'https://images.unsplash.com/photo-1551717743-49959800b1f6?w=512&h=512&fit=crop',
    'ukiyo_e.jpg': 'https://images.unsplash.com/photo-1528360983277-13d401cdc186?w=512&h=512&fit=crop',
    'art_nouveau.jpg': 'https://images.unsplash.com/photo-1547891654-e66ed7ebb968?w=512&h=512&fit=crop',
    'bauhaus.jpg': 'https://images.unsplash.com/photo-1561214115-f2f134cc4912?w=512&h=512&fit=crop',
    'psychedelic.jpg': 'https://images.unsplash.com/photo-1567096945613-3e26c97b5c39?w=512&h=512&fit=crop',
    'renaissance.jpg': 'https://images.unsplash.com/photo-1577083552431-6e5fd75a9160?w=512&h=512&fit=crop',
    'japanese_ink.jpg': 'https://images.unsplash.com/photo-1582561424780-1fd47648a2f0?w=512&h=512&fit=crop',
}

def download_image(url, timeout=15):
    """Download image from URL with fallback"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    try:
        response = requests.get(url, headers=headers, timeout=timeout, verify=False)
        if response.status_code == 200:
            return Image.open(BytesIO(response.content))
    except Exception as e:
        pass
    return None

def download_to_folder(urls, folder):
    """Download all URLs to a specific folder"""
    success = 0
    failed = 0
    for filename, url in urls.items():
        if os.path.exists(os.path.join(folder, filename)):
            print(f"  [EXISTS] {filename}")
            success += 1
            continue

        img = download_image(url)
        if img:
            try:
                img = img.convert('RGB')
                img = img.resize((512, 512), Image.LANCZOS)
                img.save(os.path.join(folder, filename), quality=90)
                print(f"  [OK] {filename}")
                success += 1
            except Exception as e:
                print(f"  [ERR] {filename}: {e}")
                failed += 1
        else:
            print(f"  [FAIL] {filename}")
            failed += 1
    return success, failed

if __name__ == '__main__':
    print("="*60)
    print("DOWNLOADING IMAGES FOR NEURALART")
    print("="*60)

    os.makedirs('content_data', exist_ok=True)
    os.makedirs('style_data', exist_ok=True)

    print("\nDownloading CONTENT images...")
    c_ok, c_fail = download_to_folder(content_urls, 'content_data')
    print(f"Content: {c_ok} OK, {c_fail} failed")

    print("\nDownloading STYLE images...")
    s_ok, s_fail = download_to_folder(style_urls, 'style_data')
    print(f"Style: {s_ok} OK, {s_fail} failed")

    # Count total
    content_count = len([f for f in os.listdir('content_data') if f.endswith(('.jpg','.png','.jpeg'))])
    style_count = len([f for f in os.listdir('style_data') if f.endswith(('.jpg','.png','.jpeg'))])
    print(f"\nTotal: {content_count} content images, {style_count} style images")
    print("="*60)
