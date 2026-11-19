"""Fixed identifiers only; no scientific computation on the control host."""
import hashlib

ROOTS=(1,2,3)
PEERS=('mortal-582500','s42')

def seed(label):
    return [int.from_bytes(hashlib.sha256(('FS7-v1:'+label).encode()).digest()[:8],'little'),202611260001]

def original_manifest():
    training=[];evaluation=[]
    for root in ROOTS:
        for block in range(32):
            for seat in range(4):
                training.append(dict(id=f'FS7-R{root}-train-{block:02d}-{seat}',root=root,block=block,seat=seat,seed=seed(f'train-R{root}-{block}')))
    for variant in ['initial','R1','R2','R3']:
        for peer in PEERS:
            for block in range(8):
                for seat in range(4):
                    evaluation.append(dict(id=f'FS7-{variant}-{peer}-{block:02d}-{seat}',variant=variant,peer=peer,block=block,seat=seat,seed=seed(f'dev-{block}')))
    return dict(schema='mahjong-FS7-three-root-native-policy-plan-v1',training=training,evaluation=evaluation,
        maximum_training_hanchans=384,maximum_training_player_trajectories=1536,development_hanchans=256,
        existing_development_results_reused=0,final_holdout=False)


def manifest():
    plan=original_manifest()
    plan.update(schema='mahjong-FS7B-three-root64-budget-prefix-plan-v1',
        training=[v for v in plan['training'] if v['block']<16],
        maximum_training_hanchans=192,maximum_training_player_trajectories=768,
        existing_development_results_reused=64,inherited_training_prefix_hanchans=16,
        original384_plan_complete=False)
    return plan
