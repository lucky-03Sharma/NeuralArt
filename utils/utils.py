from torch.utils.data  import Dataset
import os
import PIL.Image as Image

class ImageFolderDataset(Dataset):
    def __init__(self, root , transform=None):
        self.root = root
        self.transform = transform  
        self.files = list(os.listdir(root))
        self.files = [p for p in self.files if p.endswith(('.jpg', '.jpeg', '.png'))]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        img_path = os.path.join(self.root, self.files[index])
        image = Image.open(img_path)

        if self.transform:
            image = self.transform(image)