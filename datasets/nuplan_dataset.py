import os
from typing import Optional, List
import torch
from torch_geometric.data import Dataset, Batch
from utils import TemporalData 

class NuPlanHiVTDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = "train",
        transform=None,
        max_samples: Optional[int] = None,
        val_ratio: float = 0.1,
    ):
        self.split = split
        self.root = root
        self.transform = transform

        self._processed_dir = os.path.join(self.root, f"{split}_processed")
        if not os.path.isdir(self._processed_dir):
            if os.path.isdir(self.root):
                self._processed_dir = self.root
            else:
                raise FileNotFoundError(f"Processed directory not found: {self.root}")

        all_files = sorted(f for f in os.listdir(self._processed_dir) if f.endswith(".pt"))

        if not all_files:
            raise FileNotFoundError(f"No .pt files found in: {self._processed_dir}")

        split_idx = int(len(all_files) * (1.0 - val_ratio))
        if self.split == "train":
            self._processed_file_names = all_files[:split_idx]
        else:
            self._processed_file_names = all_files[split_idx:]

        if max_samples is not None:
            self._processed_file_names = self._processed_file_names[:max_samples]

        super().__init__(root, transform=transform)

    @property
    def processed_dir(self) -> str:
        return self._processed_dir

    @property
    def processed_file_names(self) -> List[str]:
        return self._processed_file_names

    def _sanitize(self, data):
        keys_to_remove = ['seq_id', 'city', 'av_index', 'agent_index']
        for k in keys_to_remove:
            if hasattr(data, k):
                delattr(data, k)
            if k in data: 
                data.pop(k, None)

        if 'rotate_angles' in data and not torch.is_tensor(data['rotate_angles']):
            data['rotate_angles'] = torch.tensor(data['rotate_angles'], dtype=torch.float32)

        if hasattr(data, "lane_actor_index"):
            lai = data.lane_actor_index
            if not torch.is_tensor(lai):
                data.lane_actor_index = torch.empty((2, 0), dtype=torch.long)
            elif lai.numel() == 0:
                data.lane_actor_index = lai.reshape(2, 0)
            elif lai.dim() == 1 and lai.size(0) == 2:
                data.lane_actor_index = lai.reshape(2, 1)

        if hasattr(data, "lane_actor_vectors"):
            lav = data.lane_actor_vectors
            if not torch.is_tensor(lav):
                data.lane_actor_vectors = torch.empty((0, 2), dtype=torch.float)
            elif lav.numel() == 0:
                data.lane_actor_vectors = lav.reshape(0, 2)

        if hasattr(data, "lane_vectors"):
            lv = data.lane_vectors
            if not torch.is_tensor(lv):
                data.lane_vectors = torch.empty((0, 2), dtype=torch.float)
            elif lv.numel() == 0:
                data.lane_vectors = lv.reshape(0, 2)

        if hasattr(data, "edge_index"):
            ei = data.edge_index
            if ei.numel() == 0:
                data.edge_index = ei.reshape(2, 0)
            elif ei.dim() == 1 and ei.size(0) == 2:
                data.edge_index = ei.reshape(2, 1)

        return data

    def len(self) -> int:
        return len(self._processed_file_names)

    def get(self, idx: int) -> TemporalData:
        path = os.path.join(self.processed_dir, self._processed_file_names[idx])
        data = torch.load(path)
        data = self._sanitize(data)
        assert isinstance(data, TemporalData)
        assert hasattr(data, 'ego_candidate_paths') and hasattr(data, 'ego_candidate_mask'), (
            f"{path} is missing ego_candidate_paths/ego_candidate_mask -- this .pt was preprocessed "
            f"before the ego lane-conditioned trajectory head was added. Reprocess with the updated "
            f"nuplan_preprocessor.py into a fresh output directory."
        )
        return data

    @staticmethod
    def collate_fn(batch: List[TemporalData]) -> Batch:
        return Batch.from_data_list(batch)