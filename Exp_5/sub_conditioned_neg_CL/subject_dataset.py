from collections import Counter, defaultdict
import numpy as np
import torch
from pretrain_dataloader import TarShardDataset

class SubjectQueueDataset(TarShardDataset):
    def __init__(self,*args,drop_singleton_anchors=True,**kwargs):
        super().__init__(*args,**kwargs)
        self._sample_id_offset = 0 if self.split == "train" else 1_000_000_000
        groups=defaultdict(list)
        for i,s in enumerate(self.sample_subject_keys): groups[s].append(i)
        keep=np.asarray([i for ids in groups.values() if (len(ids)>1 or not drop_singleton_anchors) for i in ids],dtype=np.int64)
        self.excluded_singleton_anchors=len(self.sample_keys)-len(keep)
        self.sample_dataset_ids=self.sample_dataset_ids[keep]; self.sample_tar_ids=self.sample_tar_ids[keep]
        self.sample_keys=[self.sample_keys[int(i)] for i in keep]; self.sample_subject_keys=[self.sample_subject_keys[int(i)] for i in keep]
        self.dataset_sample_counts=dict(Counter(self.dataset_names[int(i)] for i in self.sample_dataset_ids.tolist()))
    def __getitem__(self,index):
        item=super().__getitem__(index)
        return {'anchor':item['signal'],'subject_id':item['subject_label'],'sample_id':self._sample_id_offset + index}

def collate_subject_queue(batch):
    return {'anchor':torch.stack([x['anchor'] for x in batch]),'subject_id':torch.tensor([x['subject_id'] for x in batch]),'sample_id':torch.tensor([x['sample_id'] for x in batch])}
