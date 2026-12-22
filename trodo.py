"""Screen CIFAR-10 ResNet-18 checkpoints with transformed clean probes."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torchvision.datasets import CIFAR10
from torchvision.models import resnet18


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'benign', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--positive', nargs='+', type=Path, required=True)
    for name in ('calibration', 'test'):
        p.add_argument('--'+name, nargs='+', type=int, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args = p.parse_args(argv)
    ids = args.calibration + args.test
    if len(set(ids)) != len(ids) or len({d.name for d in args.positive}) != len(args.positive):
        p.error('Use unique checkpoint IDs across splits and unique positive directory names')
    return args


def transform(batch, i, seed):
    rng = random.Random(seed+i)
    x = batch[i]
    mode = rng.randrange(5)
    if mode == 0:
        return x.rot90(1, (1,2))
    if mode == 1:
        h,w = rng.randint(4,10), rng.randint(4,10)
        def patch():
            a,b = rng.randint(0,32-h), rng.randint(0,32-w)
            return (slice(None),slice(a,a+h),slice(b,b+w))
        out = x.clone()
        src,dst = patch(),patch()
        out[dst] = x[src]
        return out
    if mode == 4:
        j = rng.randrange(len(batch)-1)
        return .7*x + .3*batch[j+(j>=i)]
    axis = torch.linspace(-1,1,32)
    grid = torch.stack(torch.meshgrid(axis,axis,indexing='xy'),-1)
    if mode == 2:
        amp = torch.tensor([rng.uniform(.1,.25) for _ in range(2)])
        freq = torch.tensor([rng.randint(2,5) for _ in range(2)])
        phase = torch.tensor([rng.random()*math.tau for _ in range(2)])
        delta = amp * torch.sin(grid.flip(-1)*freq*math.pi + phase)
    else:
        g = torch.Generator().manual_seed(seed+i)
        field = torch.rand((1,2,4,4),generator=g)*2-1
        delta = rng.uniform(.06,.18)*F.interpolate(field,32,mode='bicubic',align_corners=True)[0].movedim(0,-1)
    return F.grid_sample(x[None],(grid+delta)[None],padding_mode='reflection',align_corners=True)[0].clamp(0,1)


def confidence(model, pixels):
    mean = pixels.new_tensor([.4914,.4822,.4465])[:,None,None]
    std = pixels.new_tensor([.2023,.1994,.2010])[:,None,None]
    return model((pixels-mean)/std).softmax(1).max(1).values


def refine(model, x, seed):
    eps = 1/255
    generator = torch.Generator(device=x.device).manual_seed(seed)
    y = (x + torch.empty_like(x).uniform_(-eps,eps,generator=generator)).clamp(0,1)
    for _ in range(10):
        score = confidence(model,y.requires_grad_()).sum()
        grad, = torch.autograd.grad(score,y)
        step = y.detach() + (eps/4)*grad.sign()
        y = (x + (step-x).clamp(-eps,eps)).clamp(0,1)
    return y


def summarize(calibration, clean, positive):
    cut = float(np.quantile(calibration,.95))
    scores = np.array(clean+positive)
    labels = [0]*len(clean)+[1]*len(positive)
    return dict(threshold=cut, auc=float(roc_auc_score(labels,scores)),
                tpr=float(np.mean(np.array(positive)>cut)), fpr=float(np.mean(np.array(clean)>cut)),
                f1=float(f1_score(labels,scores>cut)))


def main():
    args = parse()
    if args.output.exists() or args.output.suffix != '.json':
        raise ValueError('Specify a new JSON file')
    dataset = CIFAR10(args.data,train=False)
    indices = np.random.default_rng(args.seed).choice(len(dataset),64,replace=False)
    batch = torch.from_numpy(dataset.data[indices]).permute(0,3,1,2).float()/255
    x = torch.stack([transform(batch,i,args.seed) for i in range(64)]).to(args.device)
    model = resnet18(num_classes=10).eval().requires_grad_(False).to(args.device)
    rows, seen = [], set()

    def group(folder, ids, split):
        scores = []
        for i in ids:
            path = folder / f'{i}.pth'
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError('Repeated checkpoint bytes')
            seen.add(digest)
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            before = confidence(model,x).double()
            after = confidence(model,refine(model,x,args.seed)).double()
            score = float((after-before).mean())
            rows.append(dict(split=split,folder=folder.name,id=i,sha256=digest,score=score,
                             before=before.tolist(),after=after.tolist()))
            scores.append(score)
            print(split,folder.name,i,score,flush=True)
        return scores

    cal = group(args.benign,args.calibration,'calibration')
    clean = group(args.benign,args.test,'clean')
    summary = {d.name:summarize(cal,clean,group(d,args.test,'positive')) for d in args.positive}
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('x') as out:
        json.dump(dict(seed=args.seed,indices=indices.tolist(),rows=rows,summary=summary),out,allow_nan=False)
    print(summary)


if __name__ == '__main__':
    main()
