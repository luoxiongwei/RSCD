"""Record the detached controller without changing training or validation."""
import json
from pathlib import Path

import torch
from mmengine.hooks import Hook
from opencd.registry import HOOKS


@HOOKS.register_module()
class DynamicSCNPRecordHook(Hook):
    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if runner.iter >= 2 and (runner.iter + 1) % 50:
            return
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        criterion = model.decode_head.loss_decode
        if runner.rank == 0:
            row = dict(iter=runner.iter+1, epoch=runner.epoch+1, **criterion.last_stats)
            diagnostics = getattr(getattr(model, 'neck', None), 'last_diagnostics', {})
            if diagnostics:
                values = torch.stack(tuple(diagnostics.values())).detach().tolist()
                row['neck'] = dict(zip(diagnostics, values))
            with (Path(runner.work_dir)/'dynamic_scnp.jsonl').open('a') as handle:
                handle.write(json.dumps(row, allow_nan=False)+'\n')
            runner.logger.info('Dynamic SCNP %s', row)
