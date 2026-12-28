from pathlib import Path

import torch


def get_tokenizer(args):
    from transformers import AutoTokenizer
    if args.tokenizer == 'xlm':
        cfg_name = 'xlm-roberta-base'
    else:
        cfg_name = 'bert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(cfg_name)
    return tokenizer

def get_vlnbert_models(args, config=None):
    
    from transformers import PretrainedConfig
    from models.vilmodel import GlocalTextPathNavCMT
    
    if args.tokenizer == 'xlm':
        cfg_name = 'xlm-roberta-base'
    else:
        cfg_name = 'bert-base-uncased'
    vis_config = config if config is not None else PretrainedConfig.from_pretrained(cfg_name)

    if args.tokenizer == 'xlm':
        vis_config.type_vocab_size = 2
    
    vis_config.max_action_steps = getattr(vis_config, 'max_action_steps', 100)
    vis_config.image_feat_size = args.image_feat_size
    vis_config.angle_feat_size = args.angle_feat_size
    vis_config.obj_feat_size = args.obj_feat_size
    vis_config.obj_loc_size = 3
    vis_config.num_l_layers = args.num_l_layers
    vis_config.num_pano_layers = args.num_pano_layers
    vis_config.num_x_layers = args.num_x_layers
    vis_config.graph_sprels = args.graph_sprels
    vis_config.glocal_fuse = args.fusion == 'dynamic'

    vis_config.fix_lang_embedding = args.fix_lang_embedding
    vis_config.fix_pano_embedding = args.fix_pano_embedding
    vis_config.fix_local_branch = args.fix_local_branch

    vis_config.update_lang_bert = not args.fix_lang_embedding
    vis_config.output_attentions = True
    vis_config.pred_head_dropout_prob = 0.1
    vis_config.dropout_ratio = 0.5
    vis_config.use_lang2visn_attn = False
        
    vis_config.ground_objects = args.dataset in ('reverie', 'soon')
    model = GlocalTextPathNavCMT(vis_config)
    if getattr(args, 'resume_file', None):
        # A strict full resume restores both learned heads and their priors.
        return model
    if getattr(args, 'test', False):
        raise ValueError('Evaluation requires --resume_file with trained HSPR heads')
    directory = getattr(args, 'knowledge_dir', None)
    if args.bert_ckpt_file:
        path = Path(args.bert_ckpt_file)
        weights = torch.load(path, map_location='cpu')
        state = {}
        parameters = dict(model.named_parameters())
        for key, value in weights.items():
            if key.startswith('module.'):
                key = key[7:]
            if key.startswith('bert.'):
                key = key[5:]
            if key in parameters:
                state[key] = value
        missing = model.load_state_dict(state, strict=False).missing_keys
        required = [k for k in missing if k.startswith(('region_classifier.', 'target_classifier.'))]
        if required:
            raise ValueError(f'Missing pretrained room classifiers {required}. Rerun RC pretraining.')
        directory = directory or path.parent.parent / 'knowledge'
    if not directory:
        raise ValueError('Provide --bert_ckpt_file or a training-only --knowledge_dir')
    model.load_knowledge(directory)
    return model
