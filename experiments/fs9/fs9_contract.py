"""A prospective total104CU contract; no authorization is created here."""
from fs9_plan import manifest


def authorization(a):
    e = a.get('FS9_delta_approval', {})
    if (a.get('approved') is not True or a.get('maximum_additional_compute_units') != 104
            or a.get('additional_GPU_cap_seconds') != 122200
            or a.get('starting_GPU_seconds') != 206225
            or a.get('authorized_global_cap_seconds') != 328425
            or a.get('starting_compute_unit_balance') != 250.66
            or a.get('storage_scope_cap_bytes') != 42 * 1024**3
            or a.get('storage_scope_approved') is not True
            or a.get('purchase_authorized') is not False
            or a.get('automatic_purchase_authorized') is not False
            or a.get('quota_reset') is not False
            or a.get('scientific_compute_location') != 'Colab only'
            or e.get('approved_total_CU') != 104 or e.get('previous_total_CU') != 100
            or not e.get('actual_user_answer') or not e.get('user_message_reference')
            or not e.get('recorded_UTC') or not e.get('reviewed_proposal_SHA256')
            or e.get('spent_secondary_seconds_retained') != 116177):
        raise PermissionError('actual explicit approval of total104CU and retained original costs is required')
    if (a['future_storage_allocation']['allocated_bytes'] != 121 * 1024**2
            or a['future_storage_allocation']['FS6_allocated_bytes_retained'] != 119 * 1024**2
            or a['future_storage_allocation']['current_generic_unallocated_bytes'] != 1024**2
            or a['local_control_storage_allocation']['allocated_bytes'] != 15 * 1024**2):
        raise ValueError('local15MiB/generic1MiB inside original256MiB is required')


def validate(job):
    authorization(job['budget_authorization'])
    if job.get('execution_authorized') is not True:
        raise PermissionError('an unapproved proposal is not executable')
    expected = dict(schema='mahjong-FS9-fixed-aux-learning-v1', entry_worker='fs9_run.py',
                    attempt_GPU_cap_seconds=6000, maximum_training_games=192,
                    maximum_optimizer_steps=96, maximum_actual_optimizer_calls=384,
                    maximum_development_games=384, inherited_development_games=512,
                    maximum_persistent_output_bytes=65 * 1024**2,
                    remaining_study_output_reserve_bytes=65 * 1024**2,
                    new_CPU_allocations=0, new_teacher_labels=0, automatic_promotion=False,
                    final_holdout=False, retained_global_GPU_seconds=322402,
                    retained_study_GPU_seconds=116177, retained_FS7_GPU_seconds=7459)
    if any(job.get(k) != v for k, v in expected.items()) or job['manifest'] != manifest():
        raise ValueError('complete fixed three-root/192train/384new-eval/six-state scope differs')
    if len(job['files']) != job['expected_source_files']:
        raise ValueError('complete source coverage required')
    if job['future_storage_allocation'] != job['budget_authorization']['future_storage_allocation']:
        raise ValueError('same-envelope121MiB cloud allocation required')


def deadlines(beginning, cap):
    if cap != 6000:
        raise ValueError('the complete6000-second owned GPU interval must fit before allocation')
    return dict(science_stop_before=beginning + 5640, worker_stop_before=beginning + 5760,
                controller_stop_before=beginning + 5820, service_RuntimeMaxSec=6120,
                service_TimeoutStopSec=20, owned_stop_before=beginning + 6000)
