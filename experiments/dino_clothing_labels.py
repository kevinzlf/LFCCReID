#!/usr/bin/env python3
"""DINOv3 and Grounding-DINO as clothing-labelling sources, tested the same way as CLIP.

Same protocol as clip_clothing_labels.py: sample identities, cluster each identity's
images, and ask what fraction of same-(identity, date) pairs land in one cluster,
against the chance level of the same clustering. A method that cannot beat chance on
this proxy cannot supply clothing labels.

Two variants:
  dino      -- DINOv3 ViT-B/16 embedding of the whole crop
  grounding -- Grounding-DINO detects garment boxes, DINOv3 embeds the torso box only
"""
from __future__ import annotations
import argparse, collections, re, os
from pathlib import Path
import numpy as np, torch

PAT = re.compile(r'^p(\d+)_c(\d+)_(\d{8})_(\d{6})_\d+_bbox')

def sample(root, ids, per_id, seed=0):
    rows = []
    for line in (Path(root)/'train-set-bbox.txt').read_text().splitlines():
        n = line.split(',')[0]; m = PAT.match(n)
        if m: rows.append((str(Path(root)/'train-set'/n), int(m.group(1)), m.group(3)))
    by = collections.defaultdict(list)
    for r in rows: by[r[1]].append(r)
    rng = np.random.default_rng(seed)
    pick = rng.choice(sorted(by), min(ids, len(by)), replace=False)
    S = []
    for pid in pick:
        it = by[pid]; rng.shuffle(it); S += it[:per_id]
    return S

def km(X, k, iters=30, seed=0):
    r = np.random.default_rng(seed); k = min(k, len(X))
    C = X[r.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        s = np.zeros((k, X.shape[1]), dtype=np.float64); np.add.at(s, a, X)
        c = np.bincount(a, minlength=k).astype(np.float64)
        newC = s/np.maximum(c,1e-12)[:,None]
        if (c==0).any(): newC[c==0] = C[c==0]
        newC /= (np.linalg.norm(newC,axis=1,keepdims=True)+1e-12)
        C = newC
    return (X @ C.T).argmax(1)

def agree(lab, y, day):
    same = tot = 0
    for pid in np.unique(y):
        idx = np.where(y == pid)[0]
        for i in range(len(idx)):
            for j in range(i+1, len(idx)):
                if day[idx[i]] == day[idx[j]]:
                    tot += 1; same += int(lab[idx[i]] == lab[idx[j]])
    return same/max(tot,1), tot

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(Path.home() / 'datasets/reid/raws/DeepChange'))
    ap.add_argument('--ids', type=int, default=120); ap.add_argument('--per-id', type=int, default=24)
    ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--batch', type=int, default=48)
    ap.add_argument('--variant', default='dino', choices=['dino', 'grounding'])
    a = ap.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    S = sample(a.root, a.ids, a.per_id)
    y = np.array([s[1] for s in S]); day = np.array([s[2] for s in S])
    print(f'[data] {len(S)} images, {len(set(y))} identities', flush=True)
    dev = torch.device(f'cuda:{a.gpu}')

    import timm, torchvision.transforms as T
    from PIL import Image
    dino = timm.create_model('vit_base_patch16_dinov3.lvd1689m', pretrained=True, num_classes=0).to(dev).eval()
    tf = T.Compose([T.Resize((256,128)), T.ToTensor(),
                    T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
    det = None
    if a.variant == 'grounding':
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        mid = 'IDEA-Research/grounding-dino-tiny'
        det = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to(dev).eval()
        proc = AutoProcessor.from_pretrained(mid)
        PROMPT = 'clothing. shirt. jacket. coat. pants. dress.'

    feats = []
    with torch.no_grad():
        for i in range(0, len(S), a.batch):
            chunk = S[i:i+a.batch]
            ims = [Image.open(s[0]).convert('RGB') for s in chunk]
            if det is not None:
                crops = []
                for im in ims:
                    inp = proc(images=im, text=PROMPT, return_tensors='pt').to(dev)
                    out = det(**inp)
                    r = proc.post_process_grounded_object_detection(
                        out, inp['input_ids'], threshold=0.25, text_threshold=0.2,
                        target_sizes=[im.size[::-1]])[0]
                    if len(r['boxes']):
                        bx = r['boxes'][0].tolist()
                        crops.append(im.crop((bx[0], bx[1], bx[2], bx[3])))
                    else:
                        crops.append(im)
                ims = crops
            x = torch.stack([tf(im) for im in ims]).to(dev)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                f = dino(x)
            feats.append(torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy())
    F = np.concatenate(feats)

    lab = np.zeros(len(S), dtype=int); off = 0
    for pid in np.unique(y):
        idx = np.where(y == pid)[0]; k = max(2, len({day[i] for i in idx}))
        lab[idx] = km(F[idx], k) + off; off += k + 1
    frac, n = agree(lab, y, day)
    rng = np.random.default_rng(0); ch = []
    for _ in range(5):
        p = lab.copy()
        for pid in np.unique(y):
            idx = np.where(y == pid)[0]; rng.shuffle(p[idx])
        ch.append(agree(p, y, day)[0])
    print(f'[{a.variant}] same-day pairs {n}: clustered together {frac*100:.1f}% '
          f'(chance {np.mean(ch)*100:.1f}%)', flush=True)

if __name__ == '__main__':
    main()
