"""
Extended Training Script for AdaIN Style Transfer
Optimized for CPU training with Intel UHD Graphics
Target: 16,000+ iterations for quality style transfer
"""

import torch
from torch.utils.data import DataLoader
import torch.optim as optim
from pathlib import Path
from utils.utils import *
from utils.models import VGGEncoder, Decoder
from tqdm import tqdm
from torchvision.utils import save_image
import time
import json


def main():
    # =====================================================
    # TRAINING CONFIGURATION
    # =====================================================
    config = {
        'experiment': 'trial7_extended',
        'content_dir': r'C:\Users\smile_3\Desktop\NeuralArt\content_data',
        'style_dir': r'C:\Users\smile_3\Desktop\NeuralArt\style_data',
        'vgg_path': r'C:\Users\smile_3\Desktop\NeuralArt\vgg_normalised.pth',

        # Image settings - 128px for fast CPU training
        # (decoder generalizes to any resolution at inference)
        'final_size': 128,
        'content_size': 256,
        'style_size': 256,
        'crop': True,

        # Training settings
        'batch_size': 2,
        'lr': 1e-4,
        'lr_decay': 5e-6,       # Very gentle decay for long training
        'epochs': 1000,          # ~16,000 iterations total
        'content_weight': 1.0,
        'style_weight': 10.0,
        'grad_clip': 5.0,        # Gradient clipping for stability

        # Logging & saving
        'log_interval': 10,      # Print loss every N epochs
        'sample_interval': 25,   # Save sample outputs every N epochs
        'checkpoint_interval': 100,  # Save model checkpoint every N epochs

        # Resume (set to True and provide paths to continue training)
        'resume': False,
        'decoder_path': None,
        'optimizer_path': None,
    }

    device = torch.device("cpu")

    # CPU optimizations
    torch.set_num_threads(4)
    if hasattr(torch.backends, 'mkldnn'):
        torch.backends.mkldnn.enabled = True

    save_dir = Path('experiment') / config['experiment']
    save_dir.mkdir(exist_ok=True, parents=True)

    # Save config
    with open(save_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    print("=" * 60)
    print("  AdaIN Style Transfer - Extended CPU Training")
    print("=" * 60)
    print(f"  Device:        {device}")
    print(f"  Image size:    {config['final_size']}px")
    print(f"  Batch size:    {config['batch_size']}")
    print(f"  Epochs:        {config['epochs']}")
    print(f"  Learning rate: {config['lr']}")
    print(f"  Style weight:  {config['style_weight']}")
    print(f"  Experiment:    {config['experiment']}")
    print("=" * 60)

    # =====================================================
    # DATA LOADING
    # =====================================================
    content_transform = get_transform(config['content_size'], config['crop'], config['final_size'])
    style_transform = get_transform(config['style_size'], config['crop'], config['final_size'])

    content_dataset = ImageFolderDataset(config['content_dir'], content_transform)
    style_dataset = ImageFolderDataset(config['style_dir'], style_transform)

    content_dataloader = DataLoader(
        content_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        drop_last=True,
        num_workers=0
    )
    style_dataloader = DataLoader(
        style_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        drop_last=True,
        num_workers=0
    )

    iters_per_epoch = min(len(content_dataloader), len(style_dataloader))
    total_iters = iters_per_epoch * config['epochs']

    print(f"\n  Content images: {len(content_dataset)} ({len(content_dataloader)} batches)")
    print(f"  Style images:   {len(style_dataset)} ({len(style_dataloader)} batches)")
    print(f"  Iters/epoch:    {iters_per_epoch}")
    print(f"  Total iters:    {total_iters}")
    print()

    # =====================================================
    # MODEL SETUP
    # =====================================================
    encoder = VGGEncoder(config['vgg_path']).to(device)
    decoder = Decoder().to(device)

    optimizer = optim.Adam(decoder.parameters(), lr=config['lr'])
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: 1.0 / (1.0 + config['lr_decay'] * epoch)
    )

    if config['resume'] and config['decoder_path']:
        print(f"  Resuming from: {config['decoder_path']}")
        decoder.load_state_dict(torch.load(config['decoder_path'], map_location=device))
        if config['optimizer_path']:
            optimizer.load_state_dict(torch.load(config['optimizer_path'], map_location=device))

    encoder.eval()
    mse_loss = torch.nn.MSELoss()

    # =====================================================
    # TRAINING LOOP
    # =====================================================
    best_loss = float('inf')
    start_time = time.time()
    global_iter = 0
    loss_history = []

    # Keep fixed samples for consistent visualization
    fixed_content = None
    fixed_style = None

    print("  Training started!")
    print("-" * 60)

    for epoch in range(config['epochs']):
        epoch_loss = 0.0
        epoch_closs = 0.0
        epoch_sloss = 0.0
        n_batches = 0

        progress_bar = tqdm(
            zip(content_dataloader, style_dataloader),
            total=iters_per_epoch,
            desc=f"Epoch {epoch+1:4d}/{config['epochs']}",
            leave=False
        )

        for content_batch, style_batch in progress_bar:
            # Save first batch as fixed reference
            if fixed_content is None:
                fixed_content = content_batch.clone()
                fixed_style = style_batch.clone()

            content_batch = content_batch.to(device)
            style_batch = style_batch.to(device)

            # Forward pass through encoder
            c_feats = encoder(content_batch)
            s_feats = encoder(style_batch)

            # AdaIN
            t = adaptive_instance_normalization(c_feats[-1], s_feats[-1])

            # Decode
            g = decoder(t)

            # Encode generated image
            g_feats = encoder(g)

            # Content loss
            loss_c = mse_loss(g_feats[-1], t) * config['content_weight']

            # Style loss (mean + std matching across layers)
            loss_s = torch.tensor(0.0, device=device)
            for g_f, s_f in zip(g_feats, s_feats):
                g_mean, g_std = calc_mean_std(g_f)
                s_mean, s_std = calc_mean_std(s_f)
                loss_s += mse_loss(g_mean, s_mean) + mse_loss(g_std, s_std)
            loss_s = loss_s * config['style_weight']

            loss = loss_c + loss_s

            # Backward pass
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), config['grad_clip'])

            optimizer.step()

            # Track losses
            epoch_loss += loss.item()
            epoch_closs += loss_c.item()
            epoch_sloss += loss_s.item()
            n_batches += 1
            global_iter += 1

            progress_bar.set_postfix({
                'L': f'{loss.item():.3f}',
                'C': f'{loss_c.item():.3f}',
                'S': f'{loss_s.item():.3f}'
            })

        scheduler.step()

        # Average losses for this epoch
        avg_loss = epoch_loss / max(n_batches, 1)
        avg_closs = epoch_closs / max(n_batches, 1)
        avg_sloss = epoch_sloss / max(n_batches, 1)

        loss_history.append({
            'epoch': epoch + 1,
            'loss': avg_loss,
            'content_loss': avg_closs,
            'style_loss': avg_sloss,
            'lr': optimizer.param_groups[0]['lr'],
            'iter': global_iter
        })

        # Time tracking
        elapsed = time.time() - start_time
        eta = elapsed / (epoch + 1) * (config['epochs'] - epoch - 1)

        # Logging
        if (epoch + 1) % config['log_interval'] == 0:
            tqdm.write(
                f"  Epoch {epoch+1:4d}/{config['epochs']} | "
                f"Loss: {avg_loss:.4f} | C: {avg_closs:.4f} | S: {avg_sloss:.4f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.6f} | "
                f"Iter: {global_iter} | "
                f"Time: {elapsed/60:.1f}m | ETA: {eta/60:.1f}m"
            )

        # Save sample outputs
        if (epoch + 1) % config['sample_interval'] == 0:
            with torch.no_grad():
                # Use current batch
                output_current = torch.cat([content_batch, style_batch, g.clamp(0, 1)], dim=0)
                save_image(output_current, save_dir / f'sample_epoch_{epoch+1}.png',
                          nrow=config['batch_size'])

                # Also generate with fixed reference images
                if fixed_content is not None:
                    fc = fixed_content.to(device)
                    fs = fixed_style.to(device)
                    fc_feats = encoder(fc)
                    fs_feats = encoder(fs)
                    ft = adaptive_instance_normalization(fc_feats[-1], fs_feats[-1])
                    fg = decoder(ft).clamp(0, 1)
                    fixed_output = torch.cat([fc, fs, fg], dim=0)
                    save_image(fixed_output, save_dir / f'fixed_sample_epoch_{epoch+1}.png',
                              nrow=config['batch_size'])

            tqdm.write(f"  >> Saved samples at epoch {epoch+1}")

        # Save checkpoint
        if (epoch + 1) % config['checkpoint_interval'] == 0:
            torch.save(decoder.state_dict(), save_dir / f'decoder_{epoch+1}.pth')
            torch.save(optimizer.state_dict(), save_dir / f'optimizer_{epoch+1}.pth')
            tqdm.write(f"  >> Saved checkpoint at epoch {epoch+1}")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(decoder.state_dict(), save_dir / 'decoder_best.pth')
            torch.save(optimizer.state_dict(), save_dir / 'optimizer_best.pth')

        # Save loss history periodically
        if (epoch + 1) % config['checkpoint_interval'] == 0:
            with open(save_dir / 'loss_history.json', 'w') as f:
                json.dump(loss_history, f)

    # =====================================================
    # FINAL SAVE
    # =====================================================
    total_time = time.time() - start_time

    torch.save(decoder.state_dict(), save_dir / 'decoder_final.pth')
    torch.save(optimizer.state_dict(), save_dir / 'optimizer_final.pth')

    with open(save_dir / 'loss_history.json', 'w') as f:
        json.dump(loss_history, f)

    # Generate final samples with all content/style pairs
    print("\n  Generating final samples...")
    with torch.no_grad():
        if fixed_content is not None:
            fc = fixed_content.to(device)
            fs = fixed_style.to(device)
            fc_feats = encoder(fc)
            fs_feats = encoder(fs)
            ft = adaptive_instance_normalization(fc_feats[-1], fs_feats[-1])
            fg = decoder(ft).clamp(0, 1)
            final_output = torch.cat([fc, fs, fg], dim=0)
            save_image(final_output, save_dir / 'final_output.png',
                      nrow=config['batch_size'])

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print("=" * 60)
    print(f"  Total time:     {total_time/60:.1f} minutes ({total_time/3600:.1f} hours)")
    print(f"  Total iters:    {global_iter}")
    print(f"  Best loss:      {best_loss:.4f}")
    print(f"  Final loss:     {avg_loss:.4f}")
    print(f"  Saved to:       {save_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
