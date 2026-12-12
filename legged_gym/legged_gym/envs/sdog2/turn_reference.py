import numpy as np
import torch


class TurnReference:
    def __init__(self, dataset, device, bank_size=256):
        transitions = np.load(dataset, mmap_mode="r")
        planar_speed = np.linalg.norm(transitions[:, :, 13:15], axis=-1).max(axis=1)
        joint_delta = transitions[:, 1, :12] - transitions[:, 0, :12]
        step_motion = np.sqrt(np.square(joint_delta).mean(axis=1))
        rng = np.random.default_rng(5417)
        self.banks = []
        for turn_sign in (-1, 1):
            angular_speed = (turn_sign * transitions[:, :, 18]).min(axis=1)
            eligible = np.flatnonzero((planar_speed < 0.08) & (angular_speed > 0.42) & (step_motion > 0.02))
            if len(eligible) < bank_size:
                raise ValueError(f"Insufficient centered turn references for direction {turn_sign}")
            indices = rng.choice(eligible, size=bank_size, replace=False)
            joint = torch.tensor(transitions[indices, 0, :12], device=device, dtype=torch.float32)
            delta = torch.tensor(joint_delta[indices], device=device, dtype=torch.float32)
            features = torch.cat((joint / 0.30, delta / 0.055), dim=1)
            self.banks.append(features)

    def score(self, previous, current, command_yaw):
        delta = current - previous
        motion_credit = (delta.square().mean(dim=1).sqrt() / 0.025).clamp(0.0, 1.0)
        features = torch.cat((previous / 0.30, delta / 0.055), dim=1)
        result = torch.zeros_like(command_yaw)
        for bank, turn_sign in zip(self.banks, (-1, 1)):
            matches = command_yaw * turn_sign > 0
            distance = torch.cdist(features[matches], bank).square().amin(dim=1)
            result[matches] = torch.exp(-distance / features.shape[1]) * motion_credit[matches]
        return result
