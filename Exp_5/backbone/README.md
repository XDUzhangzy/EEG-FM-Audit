# Exp_5 Contrastive EEG Backbone

The shared contrastive encoder is the encoder side of Exp_2/MAE: linear patch
projection, learned canonical channel embeddings, fixed sinusoidal time
embeddings, and a six-layer Transformer. The only extension is the existing
channel_ids interface for downstream montage subsets and reorderings.

For x with shape [B, C, T] and patch size 40:

1. Linear patch embedding: [B, C, T] to [B, C, N, 256], where N=T/40.
2. Add learned canonical channel embedding and fixed time embedding to all tokens.
3. Student-only channel_mask and time_patch_ids remove tokens after positions are added.
4. Flatten remaining electrode-time tokens and process them with the Exp_2
   six-layer, four-head Transformer.
5. Mean pool the visible Transformer tokens to return [B, 256].

Input T must be divisible by 40, as in Exp_2. The public class and forward
interface remain unchanged, so the existing MoCo, subject-conditioned queue,
augmentation, trainer, and evaluation code continue to call this backbone.
