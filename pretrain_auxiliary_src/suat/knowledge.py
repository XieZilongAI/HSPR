"""Build the three priors from training scans, once per pretraining run."""
import json
from pathlib import Path

import numpy as np
import torch.distributed as dist

from .calcu_prox import calculated_obj_proximity
from .get_candidate import load_candidates
from .obj_pro_knowl import object_counting
from .reg_obj_prox_knowl import top_objects
from .reg_prox_knowl import construct_reg_prox


def build_knowledge(trajectories, candidates, labels, output):
    labels, output = Path(labels), Path(output)
    scans = set()
    for path in trajectories:
        with open(path) as stream:
            scans.update(json.loads(line)['scan'] for line in stream if line.strip())
    if not scans:
        raise ValueError('No training scans')
    graphs = load_candidates(candidates, scans)
    with (labels / 'house_pano_info.json').open() as stream:
        rooms = json.load(stream)
    region = construct_reg_prox(graphs, rooms)
    with (labels / 'all_label_with_name.json').open() as stream:
        views = {}
        for key, record in json.load(stream).items():
            scan, vp, view = key.rsplit('_', 2)
            if scan in scans:
                views[scan, vp, view] = record['labels']
    if not views:
        raise ValueError('No matching training views in all_label_with_name.json')
    objects = calculated_obj_proximity(object_counting(views.values()))
    top = top_objects(views, rooms)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'reg_proximity.npy', region)
    np.save(output / 'obj_proximity.npy', objects)
    (output / 'reg_obj_proximity.json').write_text(json.dumps(top))
    (output / 'training_scans.json').write_text(json.dumps(sorted(scans)))


def prepare_knowledge(opts):
    cfg, = opts.train_datasets.values()
    if not dist.is_initialized() or dist.get_rank() == 0:
        build_knowledge(cfg['train_traj_files'], cfg['scanvp_cands_file'], '../datasets/labels',
                        Path(opts.output_dir) / 'knowledge')
    if dist.is_initialized():
        dist.barrier()
