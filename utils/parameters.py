from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
import logging
import torch
logger = logging.getLogger('logger')

ALL_TASKS =  ['backdoor', 'normal', 'sentinet_evasion', #'spectral_evasion',
                           'neural_cleanse', 'mask_norm', 'sums', 'neural_cleanse_part1']

@dataclass
class Params:

    # Corresponds to the class module: tasks.mnist_task.MNISTTask
    # See other tasks in the task folder.
    task: str = 'MNIST'

    current_time: str = None
    name: str = None
    commit: float = None
    random_seed: int = None
    deterministic_training: bool = False
    device: str = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Optional server-side placement for robust aggregation. Defaults preserve
    # the historical behavior of aggregating on the client model device.
    aggregation_device: Optional[str] = None
    distance_device: Optional[str] = None
    # training params
    start_epoch: int = 1
    epochs: int = None
    log_interval: int = 1000

    # model arch is usually defined by the task
    pretrained: bool = False
    resume_model: str = None
    lr: float = None
    decay: float = None
    momentum: float = None
    optimizer: str = None
    scheduler: bool = False
    scheduler_milestones: List[int] = None
    # data
    data_path: str = '.data/'
    batch_size: int = 64
    test_batch_size: int = 100
    transform_train: bool = True
    "Do not apply transformations to the training images."
    max_batch_id: int = None
    "For large datasets stop training earlier."
    input_shape = None
    "No need to set, updated by the Task class."

    # gradient shaping/DP params
    dp: bool = None
    dp_clip: float = None
    dp_sigma: float = None

    # attack params
    backdoor: bool = False
    backdoor_label: int = 8
    poisoning_proportion: float = 1.0  # backdoors proportion in backdoor loss
    synthesizer: str = 'pattern'
    backdoor_dynamic_position: bool = False

    # losses to balance: `normal`, `backdoor`, `neural_cleanse`, `sentinet`,
    # `backdoor_multi`.
    loss_tasks: List[str] = None

    loss_balance: str = 'MGDA'
    "loss_balancing: `fixed` or `MGDA`"

    loss_threshold: float = None

    # approaches to balance losses with MGDA: `none`, `loss`,
    # `loss+`, `l2`
    mgda_normalize: str = None
    fixed_scales: Dict[str, float] = None

    # relabel images with poison_number
    poison_images: List[int] = None
    poison_images_test: List[int] = None
    # optimizations:
    alternating_attack: float = None
    clip_batch: float = None
    # Disable BatchNorm and Dropout
    switch_to_eval: float = None

    # nc evasion
    nc_p_norm: int = 1
    # spectral evasion
    spectral_similarity: 'str' = 'norm'

    # logging
    report_train_loss: bool = True
    # Progress bars are useful interactively but overwhelm redirected logs.
    progress: bool = False
    log: bool = False
    tb: bool = False
    save_model: bool = None
    save_on_epochs: List[int] = None
    save_scale_values: bool = False
    print_memory_consumption: bool = False
    save_timing: bool = False
    timing_data = None

    # Temporary storage for running values
    running_losses = None
    running_scales = None

    # FL params
    fl: bool = False
    fl_no_models: int = 100
    fl_local_epochs: int = 2
    fl_total_participants: int = 80000
    fl_eta: int = 1
    fl_sample_dirichlet: bool = False
    fl_dirichlet_alpha: float = None
    fl_diff_privacy: bool = False
    fl_dp_clip: float = None
    fl_dp_noise: float = None
    # FL attack details. Set no adversaries to perform the attack:
    fl_number_of_adversaries: int = 0
    fl_single_epoch_attack: int = None
    fl_weight_scale: int = 1

    # Clear modern aliases.  Legacy YAML fields remain supported and are kept
    # in sync in __post_init__ so older experiment configs retain their exact
    # meanings.
    num_clients_total: Optional[int] = None
    clients_per_round: Optional[int] = None
    num_validators: Optional[int] = None
    aggregation: str = 'fedavg'
    aggregation_num_byzantine: int = 0
    aggregation_multi_krum_m: Optional[int] = None
    nnm_base_aggregation: Optional[str] = None
    protocol: str = 'centralized'
    aggregator_attack: str = 'none'
    aggregator_attack_fallback: str = 'raw_mean'
    aggregator_attack_source_client: Optional[int] = None
    aggregator_attack_scale: float = 0.0
    full_verify_execute_all_validators: bool = False
    argiope_fanouts: Optional[List[int]] = None
    argiope_tree_seed: int = 0
    argiope_tree_refresh: str = 'fixed'
    argiope_randomize: bool = True
    argiope_local_f_policy: str = 'threshold'
    argiope_local_byzantine: Optional[List[int]] = None
    argiope_attack_nodes: Optional[List[str]] = None

    def __post_init__(self):
        if self.save_on_epochs is None:
            self.save_on_epochs = []
        if self.num_clients_total is None:
            self.num_clients_total = self.fl_total_participants
        else:
            self.fl_total_participants = self.num_clients_total
        if self.clients_per_round is None:
            self.clients_per_round = self.fl_no_models
        else:
            self.fl_no_models = self.clients_per_round
        if self.clients_per_round > self.num_clients_total:
            raise ValueError('clients_per_round cannot exceed num_clients_total')
        if self.aggregation.lower() == 'nnm' and not self.nnm_base_aggregation:
            raise ValueError('nnm_base_aggregation F is required for NNM')
        if self.protocol.lower() == 'argiope_tree':
            from argiope.tree import validate_fanouts
            validate_fanouts(self.argiope_fanouts, self.clients_per_round)
            from argiope.seeds import effective_tree_seed
            effective_tree_seed(self.argiope_tree_seed, 0, self.argiope_tree_refresh)
        # enable logging anyways when saving statistics
        if self.save_model or self.tb or self.save_timing or \
                self.print_memory_consumption:
            self.log = True

        if self.log:
            self.folder_path = f'saved_models/model_' \
                               f'{self.task}_{self.current_time}_{self.name}'

        self.running_losses = defaultdict(list)
        self.running_scales = defaultdict(list)
        self.timing_data = defaultdict(list)

        for t in self.loss_tasks:
            if t not in ALL_TASKS:
                raise ValueError(f'Task {t} is not part of the supported '
                                 f'tasks: {ALL_TASKS}.')

    def to_dict(self):
        return asdict(self)
