import os
import shutil

# Create examples directory
os.makedirs('examples', exist_ok=True)

# Get list of available images in content_data and style_data
content_images = [f for f in os.listdir('content_data') if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
style_images = [f for f in os.listdir('style_data') if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

print('Available content images:', len(content_images))
print('Available style images:', len(style_images))

# Use brad_pitt.jpg as content and sketch.png for examples
if 'brad_pitt.jpg' in content_images:
    shutil.copy('content_data/brad_pitt.jpg', 'examples/brad_pitt.jpg')
    print('Copied brad_pitt.jpg to examples/')

# Copy sketch.png if available
if 'sketch.png' in style_images:
    shutil.copy('style_data/sketch.png', 'examples/sketch.png')
    print('Copied sketch.png to examples/')

# Copy other style images for additional examples
style_for_examples = ['picasso_seated_nude_hr.jpg', 'woman_with_hat_matisse.jpg', 'starry_night.jpg']
for style_file in style_for_examples:
    if style_file in style_images:
        shutil.copy(f'style_data/{style_file}', f'examples/{style_file}')
        print(f'Copied {style_file} to examples/')

# Copy some existing output from training for stylized examples
output_files = ['experiment/trial3/output_10.png', 'experiment/trial3/output_5.png']
for output_file in output_files:
    if os.path.exists(output_file):
        # Save as different examples
        example_name = f'stylized_{len([f for f in os.listdir(\"examples\") if f.endswith('.png')]) + 1}.png'
        shutil.copy(output_file, f'examples/{example_name}')
        print(f'Created example: {example_name}')

print('\nExamples directory created with files:')
for file in sorted(os.listdir('examples')):
    path = os.path.join('examples', file)
    if os.path.isfile(path):
        size = os.path.getsize(path)
        print(f'{file} ({size:,} bytes)')
