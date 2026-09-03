import os
import shutil

# Copy all content and style images to static/uploads for the gallery
os.makedirs('static/uploads', exist_ok=True)

copied = 0
for folder in ['content_data', 'style_data']:
    for f in os.listdir(folder):
        if f.lower().endswith(('.jpg', '.png', '.jpeg')):
            src = os.path.join(folder, f)
            dst = os.path.join('static/uploads', f)
            if not os.path.exists(dst):
                shutil.copy(src, dst)
                copied += 1

print('Copied ' + str(copied) + ' images to static/uploads/')
print('Total in static/uploads: ' + str(len(os.listdir('static/uploads'))))
