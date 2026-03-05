import os, random
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

def get_transform(split='train', img_size=112):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    if split == 'train':
        return T.Compose([
            T.Resize((img_size + 20, img_size + 20)),
            T.RandomCrop(img_size),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=10),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
    else:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])

def _find_images(folder):
    imgs = []
    for ext in ['*.jpg','*.jpeg','*.png','*.JPG','*.JPEG','*.PNG','*.webp']:
        imgs.extend(folder.glob(ext))
    return sorted(set(imgs))

class CaVIDataset(Dataset):
    def __init__(self, root_dir, split='train', img_size=112, unseen_identities=None, seed=42):
        super().__init__()
        self.root_dir  = Path(root_dir)
        self.split     = split
        self.transform = get_transform(split, img_size)
        random.seed(seed)
        np.random.seed(seed)
        caricature_dir = self.root_dir / 'Caricature'
        visual_dir     = self.root_dir / 'Real'
        if not caricature_dir.exists() or not visual_dir.exists():
            raise FileNotFoundError(f"Dataset not found in {root_dir}")
        all_ids = sorted([
            d.name for d in caricature_dir.iterdir()
            if d.is_dir()
            and (visual_dir / d.name).exists()
            and len(_find_images(caricature_dir / d.name)) > 0
            and len(_find_images(visual_dir / d.name)) > 0
        ])
        print(f"[Dataset] Found {len(all_ids)} identities")
        if unseen_identities is None:
            n_unseen = max(5, int(0.05 * len(all_ids)))
            unseen_identities = all_ids[-n_unseen:]
        seen_ids = [i for i in all_ids if i not in unseen_identities]
        self.identities  = unseen_identities if split == 'unseen' else seen_ids
        self.id_to_label = {iid: idx for idx, iid in enumerate(self.identities)}
        self.num_classes = len(self.identities)
        self.caricature_paths = {}
        self.visual_paths     = {}
        for iid in self.identities:
            c_all = _find_images(caricature_dir / iid)
            v_all = _find_images(visual_dir / iid)
            if not c_all or not v_all:
                continue
            rng = random.Random(seed + abs(hash(iid)) % 99991)
            rng.shuffle(c_all)
            rng.shuffle(v_all)
            nc, nv = len(c_all), len(v_all)
            if split == 'unseen':
                c_use, v_use = c_all, v_all
            elif split == 'train':
                c_use = c_all[:max(1, int(0.70 * nc))]
                v_use = v_all[:max(1, int(0.70 * nv))]
            elif split == 'val':
                c_use = c_all[int(0.70*nc):max(int(0.70*nc)+1, int(0.85*nc))]
                v_use = v_all[int(0.70*nv):max(int(0.70*nv)+1, int(0.85*nv))]
                if not c_use: c_use = [c_all[-1]]
                if not v_use: v_use = [v_all[-1]]
            else:
                c_use = c_all[max(1, int(0.85*nc)):]
                v_use = v_all[max(1, int(0.85*nv)):]
                if not c_use: c_use = [c_all[-1]]
                if not v_use: v_use = [v_all[-1]]
            if c_use and v_use:
                self.caricature_paths[iid] = c_use
                self.visual_paths[iid]     = v_use
        self.valid_ids = sorted(self.caricature_paths.keys())
        self.pairs     = self._generate_pairs()
        print(f"[Dataset] split='{split}' | identities={len(self.valid_ids)} | pairs={len(self.pairs)}")

    def _generate_pairs(self):
        ids = self.valid_ids
        pos = []
        for iid in ids:
            for c in self.caricature_paths[iid]:
                for v in self.visual_paths[iid]:
                    pos.append((c, v, 1, self.id_to_label[iid], self.id_to_label[iid]))
        neg = []
        if len(ids) >= 2:
            target = len(pos)
            tries  = 0
            while len(neg) < target and tries < target * 30:
                tries += 1
                id1, id2 = random.sample(ids, 2)
                c = random.choice(self.caricature_paths[id1])
                v = random.choice(self.visual_paths[id2])
                neg.append((c, v, 0, self.id_to_label[id1], self.id_to_label[id2]))
        all_pairs = pos + neg
        random.shuffle(all_pairs)
        return all_pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        c_path, v_path, label, c_lbl, v_lbl = self.pairs[idx]
        try:
            c_img = Image.open(c_path).convert('RGB')
            v_img = Image.open(v_path).convert('RGB')
        except Exception:
            c_img = Image.new('RGB', (112, 112), (128, 128, 128))
            v_img = Image.new('RGB', (112, 112), (128, 128, 128))
        return {
            'caricature':    self.transform(c_img),
            'visual':        self.transform(v_img),
            'label':         torch.tensor(label, dtype=torch.float32),
            'caricature_id': torch.tensor(c_lbl,  dtype=torch.long),
            'visual_id':     torch.tensor(v_lbl,  dtype=torch.long),
        }

class VisualGalleryDataset(Dataset):
    def __init__(self, gallery_dir, img_size=112):
        self.gallery_dir    = Path(gallery_dir)
        self.transform      = get_transform('test', img_size)
        self.image_paths    = []
        self.identity_names = []
        for id_dir in sorted(self.gallery_dir.iterdir()):
            if not id_dir.is_dir():
                continue
            for img in _find_images(id_dir):
                self.image_paths.append(img)
                self.identity_names.append(id_dir.name)
        print(f"[Gallery] {len(self.image_paths)} images | {len(set(self.identity_names))} identities")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        return {'image': self.transform(img), 'path': str(self.image_paths[idx]), 'identity': self.identity_names[idx]}

def get_dataloaders(data_dir, batch_size=8, num_workers=0, unseen_identities=None, img_size=112):
    datasets = {
        split: CaVIDataset(root_dir=data_dir, split=split, img_size=img_size, unseen_identities=unseen_identities)
        for split in ['train', 'val', 'test', 'unseen']
    }
    loaders = {
        split: DataLoader(datasets[split], batch_size=batch_size, shuffle=(split=='train'),
                          num_workers=num_workers, pin_memory=False, drop_last=(split=='train'))
        for split in ['train', 'val', 'test', 'unseen']
    }
    loaders['num_classes'] = datasets['train'].num_classes
    loaders['id_to_label'] = datasets['train'].id_to_label
    return loaders
