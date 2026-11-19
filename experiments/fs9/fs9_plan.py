"""Public case identifiers only; model/statistical execution belongs to Colab."""
import hashlib

ROOTS = (1, 2, 3)
PEERS = ('mortal-582500', 's42')


def seed(label):
    return [int.from_bytes(hashlib.sha256(('FS7-v1:' + label).encode()).digest()[:8], 'little'), 202611260001]


def manifest():
    training = [dict(id=f'FS7-R{r}-train-{b:02d}-{s}', root=r, block=b, seat=s,
                     seed=seed(f'train-R{r}-{b}'))
                for r in ROOTS for b in range(16) for s in range(4)]
    evaluation = [dict(id=f'FS9-A{r}-{p}-{b:02d}-{s}', variant=f'A{r}', peer=p,
                       block=b, seat=s, seed=seed(f'dev-{b}'))
                  for r in ROOTS for p in PEERS for b in range(16) for s in range(4)]
    return dict(schema='mahjong-FS9-fixed-aux-three-root64-v1', training=training,
                evaluation=evaluation, new_training_hanchans=192,
                new_development_hanchans=384, inherited_development_hanchans=512,
                combined_development_hanchans=896, checkpoint_hanchans=[32, 64],
                starting_checkpoint='public_initial_only', final_holdout=False,
                automatic_promotion=False)
