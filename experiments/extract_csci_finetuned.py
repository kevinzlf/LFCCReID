#!/usr/bin/env python3
"""Extract DeepChange test features with the CSCI encoder fine-tuned on DeepChange."""
from __future__ import annotations
import argparse, os, re, sys
from pathlib import Path
import numpy as np, torch

C = Path.home() / 'assets/CSCI'
PAT = re.compile(r'^p(\d+)_c(\d+)')

def build(num_classes=450, extra_dim=768):
    sys.path.insert(0, str(C/'stubs')); sys.path.insert(0, str(C)); os.chdir(C)
    from config import cfg
    from model import build_model
    cfg.merge_from_file(str(C/'configs/prcc_eva02_l_cloth.yml'))
    cfg.MODEL.PRETRAIN = False; cfg.MODEL.NAME = 'eva02_img_extra_token'
    cfg.MODEL.EXTRA_DIM = extra_dim
    return build_model(cfg, num_classes, 300)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(Path.home() / 'datasets/reid/raws/DeepChange'))
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--split', default='test-set')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--batch', type=int, default=48)
    ap.add_argument('--num-classes', type=int, default=450)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    root = Path(a.root)

    model = build(a.num_classes)
    model.load_state_dict(torch.load(a.ckpt, map_location='cpu', weights_only=True), strict=False)
    dev = torch.device(f'cuda:{a.gpu}')
    model = model.to(dev).eval()

    import torchvision.transforms as T
    from PIL import Image
    tf = T.Compose([T.Resize((224,224), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])

    def index(sub):
        rows = []
        for line in (root / f'{sub}-bbox.txt').read_text().splitlines():
            n = line.split(',')[0]; m = PAT.match(n)
            if m: rows.append((str(root/sub/n), int(m.group(1)), int(m.group(2))))
        return rows

    q, g = index(f'{a.split}-query'), index(f'{a.split}-gallery')
    print(f'[{a.split}] query {len(q)} gallery {len(g)}', flush=True)

    @torch.no_grad()
    def run(items, tag):
        res = []
        for i in range(0, len(items), a.batch):
            ch = items[i:i+a.batch]
            im = torch.stack([tf(Image.open(p).convert('RGB')) for p,_,_ in ch]).to(dev)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                f = model(im)
            if isinstance(f, (tuple, list)): f = f[0]
            res.append(torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy())
            if (i//a.batch) % 60 == 0:
                print(f'  [{tag}] {min(i+a.batch,len(items))}/{len(items)}', flush=True)
        return np.concatenate(res)

    Fq, Fg = run(q, 'q'), run(g, 'g')
    np.savez_compressed(out, feat_q=Fq, feat_g=Fg,
        q_pid=np.array([x[1] for x in q]), g_pid=np.array([x[1] for x in g]),
        q_cam=np.array([x[2] for x in q]), g_cam=np.array([x[2] for x in g]))
    print(f'[dump] {out} q{Fq.shape} g{Fg.shape}')

if __name__ == '__main__':
    main()
