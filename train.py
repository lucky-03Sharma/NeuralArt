import argparse
from html import parser
from pathlib import Path

import torch

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--content_dir' , type=str,  default='C:\\Users\\smile_3\\Desktop\\NeuralArt\\content_data' , help='Path to the content images directory')
    parser.add_argument('--style_dir' , type=str,  default='C:\\Users\\smile_3\\Desktop\\NeuralArt\\style_data' , help='Path to the style images directory')
    parser.add_argument('--vgg' , type=str,  default='C:\\Users\\smile_3\\Desktop\\NeuralArt\\vgg_normalised.pth' , help ='Path to the pre-trainedVGG model')
    parser.add_argument('--experiment' , type=str,  default='C:\\Users\\smile_3\\Desktop\\NeuralArt\\experiments' , help='Path to the experiments directory')
    return parser.parse_args()
def main():
    args = parse_args()
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    save_dir = Path('experiments')/args.experiment
    save_dir.mkdir(parents=True, exist_ok=True)

    # save the arguments to a text file
    with open(save_dir/'args.txt', 'w') as args_file:
        for key,value in vars(args).items():
            args_file.write(f'{key}: {value}\n')
if __name__ == "__main__":
    main()