from __future__ import annotations

import torch


class LabelMappedSubset(torch.utils.data.Dataset):
    def __init__(
        self,
        base_dataset,
        indices=None,
        keep_labels=None,
        label_map=None,
        unknown_label=None,
    ):
        self.base_dataset = base_dataset
        self.label_map = label_map
        self.unknown_label = unknown_label

        if indices is not None:
            self.indices = list(indices)
        elif keep_labels is not None:
            keep_label_set = set(keep_labels)
            self.indices = [
                i for i, (_, y) in enumerate(base_dataset)
                if y in keep_label_set
            ]
        else:
            self.indices = list(range(len(base_dataset)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        x, y = self.base_dataset[self.indices[idx]]
        if self.label_map is not None:
            if y in self.label_map:
                y = self.label_map[y]
            elif self.unknown_label is not None:
                y = self.unknown_label
            else:
                raise KeyError(y)
        return x, y
