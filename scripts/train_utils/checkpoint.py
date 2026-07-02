"""
scripts/train_utils/checkpoint.py
==================================
Backbone checkpoint loading and freezing utilities shared by training scripts.
"""

import torch
from mst.models.dino import DinoV2ClassifierSlice


def init_backbone_from_ckpt(model, path: str):
    """Load pretrained backbone weights from a checkpoint file.

    Supports checkpoints with prefixes:
      - 'student_backbone.'  (from SSL pretrain)
      - 'backbone.'
      - no prefix
    """
    sd = torch.load(path, map_location='cpu', weights_only=False)
    missing, unexpected = [], []

    if any(k.startswith('student_backbone.') for k in sd.keys()):
        bb_prefix = 'student_backbone.'
    elif any(k.startswith('backbone.') for k in sd.keys()):
        bb_prefix = 'backbone.'
    else:
        bb_prefix = ''

    def get_component_sd(comp_name):
        prefix = f"{bb_prefix}{comp_name}."
        return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

    loaded_any = False

    if hasattr(model, 'encoder'):
        enc_sd = get_component_sd('encoder')
        if enc_sd:
            # Handle chunked_blocks <-> flat blocks key format mismatch.
            # DINOv2 hub uses chunked: blocks.{chunk}.{block_in_chunk}.xxx
            # Local constructor uses flat: blocks.{global_idx}.xxx
            model_keys = set(model.encoder.state_dict().keys())
            ckpt_keys = set(enc_sd.keys())

            model_is_chunked = any(k.startswith('blocks.0.0.') for k in model_keys)
            ckpt_is_chunked = any(k.startswith('blocks.0.0.') for k in ckpt_keys)

            if ckpt_is_chunked and not model_is_chunked:
                # Remap chunked -> flat: blocks.chunk.block.xxx -> blocks.global_idx.xxx
                print("  ⚠ Key format mismatch: ckpt=chunked, model=flat. Remapping...")
                import re
                new_enc_sd = {}
                # Find chunk size from the checkpoint keys
                chunk_indices = set()
                for k in ckpt_keys:
                    m = re.match(r'blocks\.(\d+)\.(\d+)\.', k)
                    if m:
                        chunk_indices.add((int(m.group(1)), int(m.group(2))))
                # Build chunk_id -> list of block_ids mapping
                chunks = {}
                for ci, bi in chunk_indices:
                    chunks.setdefault(ci, set()).add(bi)
                # For DINOv2 chunked_blocks with block_chunks=1: chunk 0 has all blocks
                # with Identity padding at the front (indices 0..i-1 are Identity, i is real block)
                # The real block index = bi (the second index in blocks.ci.bi.xxx)
                for k, v in enc_sd.items():
                    m = re.match(r'blocks\.(\d+)\.(\d+)\.(.*)', k)
                    if m:
                        chunk_id, block_in_chunk, rest = int(m.group(1)), int(m.group(2)), m.group(3)
                        # In chunked_blocks format, global_idx = block_in_chunk
                        # (the Identity() modules before it don't have parameters)
                        new_key = f'blocks.{block_in_chunk}.{rest}'
                        new_enc_sd[new_key] = v
                    else:
                        new_enc_sd[k] = v
                enc_sd = new_enc_sd

            elif not ckpt_is_chunked and model_is_chunked:
                # Remap flat -> chunked: blocks.global_idx.xxx -> blocks.0.global_idx.xxx
                # (assuming block_chunks=1, all blocks in chunk 0)
                print("  ⚠ Key format mismatch: ckpt=flat, model=chunked. Remapping...")
                import re
                new_enc_sd = {}
                for k, v in enc_sd.items():
                    m = re.match(r'blocks\.(\d+)\.(.*)', k)
                    if m:
                        block_idx, rest = int(m.group(1)), m.group(2)
                        new_key = f'blocks.0.{block_idx}.{rest}'
                        new_enc_sd[new_key] = v
                    else:
                        new_enc_sd[k] = v
                enc_sd = new_enc_sd

            # Handle pos_embed size mismatch (e.g. 518x518 pretrain -> 224x224 finetune)
            if 'pos_embed' in enc_sd:
                ckpt_pos = enc_sd['pos_embed']  # [1, N_ckpt, D]
                model_pos = model.encoder.pos_embed  # [1, N_model, D]
                if ckpt_pos.shape[1] != model_pos.shape[1]:
                    print(f"  ⚠ pos_embed mismatch: ckpt={ckpt_pos.shape} vs model={model_pos.shape}")
                    # Separate CLS token and patch tokens
                    cls_token_pos = ckpt_pos[:, :1, :]  # [1, 1, D]
                    patch_pos = ckpt_pos[:, 1:, :]      # [1, N_ckpt-1, D]
                    # Infer grid size from checkpoint
                    n_patches_ckpt = patch_pos.shape[1]
                    gs_ckpt = int(n_patches_ckpt ** 0.5)
                    # Infer grid size from model
                    n_patches_model = model_pos.shape[1] - 1
                    gs_model = int(n_patches_model ** 0.5)
                    # Reshape to 2D grid and interpolate
                    D = patch_pos.shape[-1]
                    patch_pos = patch_pos.reshape(1, gs_ckpt, gs_ckpt, D).permute(0, 3, 1, 2)  # [1, D, gs, gs]
                    import torch.nn.functional as F_interp
                    patch_pos = F_interp.interpolate(patch_pos, size=(gs_model, gs_model),
                                                     mode='bicubic', align_corners=False)
                    patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, D)  # [1, N_model-1, D]
                    enc_sd['pos_embed'] = torch.cat([cls_token_pos, patch_pos], dim=1)
                    print(f"  ✓ pos_embed interpolated: {ckpt_pos.shape} -> {enc_sd['pos_embed'].shape}")
            m, u = model.encoder.load_state_dict(enc_sd, strict=False)
            missing += m; unexpected += u
            loaded_any = True

    if hasattr(model, 'bottleneck'):
        bn_sd = get_component_sd('bottleneck')
        if bn_sd:
            m, u = model.bottleneck.load_state_dict(bn_sd, strict=False)
            missing += m; unexpected += u
            loaded_any = True

    if hasattr(model, 'slice_fusion'):
        sf_sd = get_component_sd('slice_fusion')
        if sf_sd:
            m, u = model.slice_fusion.load_state_dict(sf_sd, strict=False)
            missing += m; unexpected += u
            loaded_any = True

    for attr_name in ['slice_pos_emb', 'cls_token']:
        if hasattr(model, attr_name):
            key = f"{bb_prefix}{attr_name}"
            mod_sd = get_component_sd(attr_name)
            if mod_sd and hasattr(getattr(model, attr_name), 'load_state_dict'):
                m, u = getattr(model, attr_name).load_state_dict(mod_sd, strict=False)
                missing += m; unexpected += u
                loaded_any = True
            elif key in sd:
                with torch.no_grad():
                    getattr(model, attr_name).copy_(sd[key])
                loaded_any = True

    if not loaded_any:
        print(f"⚠ WARNING: Failed to load ANY weights from {path}. Checkpoint keys may not match.")
    elif missing or unexpected:
        print(f"Backbone loading details. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
        if missing: print(f"  Missing sample: {missing[:5]}")
        if unexpected: print(f"  Unexpected sample: {unexpected[:5]}")
    else:
        print(f"✓ All backbone modules successfully loaded from {path}")


def _freeze_module(m):
    """Freeze all parameters in a module and set it to eval mode."""
    if m is None:
        return
    for p in m.parameters():
        p.requires_grad = False
    m.eval()


def freeze_for_finetune(model, mode: str):
    """Freeze parts of a DinoV2ClassifierSlice for fine-tuning.

    Args:
        model: A DinoV2ClassifierSlice instance.
        mode: 'none' | 'encoder' | 'backbone'
            - 'encoder': freeze DINO encoder + bottleneck
            - 'backbone': freeze encoder + slice_fusion + pos_emb + cls_token
    """
    if not isinstance(model, DinoV2ClassifierSlice):
        print(f"[freeze] skip (not DinoV2ClassifierSlice): {type(model).__name__}")
        return

    if mode in ('encoder', 'backbone'):
        _freeze_module(model.encoder)
        if hasattr(model, 'bottleneck'):
            _freeze_module(model.bottleneck)

    if mode == 'backbone':
        if hasattr(model, 'slice_fusion'):
            _freeze_module(model.slice_fusion)
        if hasattr(model, 'slice_pos_emb'):
            try:
                model.slice_pos_emb.requires_grad_(False)
            except AttributeError:
                _freeze_module(model.slice_pos_emb)
        if hasattr(model, 'cls_token'):
            model.cls_token.requires_grad_(False)

    n_all = sum(p.numel() for p in model.parameters())
    n_tr  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[freeze] mode={mode} | trainable={n_tr}/{n_all} ({n_tr/n_all:.1%})")
