"""Pack cursor preserved across data-parallel world-size changes.

Global optimizer steps continue from the checkpoint. Epoch boundaries use packs,
so an incomplete epoch is finished before the next epoch begins.
"""


class EpochCursor:
    def __init__(self, packs, epochs, data_world, anchor_step=0, consumed=0):
        if min(packs, epochs, data_world) <= 0 or anchor_step < 0:
            raise ValueError("Invalid epoch cursor dimensions")
        if not 0 <= consumed <= packs * epochs:
            raise ValueError("Consumed packs outside the training plan")
        self.packs, self.epochs, self.data_world = packs, epochs, data_world
        self.anchor_step, self.consumed = anchor_step, consumed
        self.anchor_epoch, self.anchor_offset = divmod(consumed, packs)
        self.full_steps = (packs + data_world - 1) // data_world
        self.first_steps = (
            (packs - self.anchor_offset + data_world - 1) // data_world
            if self.anchor_epoch < epochs
            else 0
        )
        self.target_step = (
            anchor_step
            + self.first_steps
            + max(0, epochs - self.anchor_epoch - 1) * self.full_steps
        )

    def position(self, completed_step):
        delta = completed_step - self.anchor_step
        if delta < 0 or completed_step > self.target_step:
            raise ValueError("Global step outside cursor plan")
        if completed_step == self.target_step:
            return self.epochs, 0
        if delta < self.first_steps:
            return self.anchor_epoch, self.anchor_offset + delta * self.data_world
        epoch_delta, within = divmod(delta - self.first_steps, self.full_steps)
        return self.anchor_epoch + 1 + epoch_delta, within * self.data_world

    def assignment(self, step, rank):
        if not 0 <= rank < self.data_world or step >= self.target_step:
            raise ValueError("Invalid data rank or completed training plan")
        _, first = self.position(step)
        active = min(self.data_world, self.packs - first)
        return (
            (first + rank, self.data_world / active) if rank < active else (None, 0.0)
        )

    def epoch_index_for_update(self, completed_step):
        return self.position(completed_step - 1)[0]

    def checkpoint_due(self, completed_step, saves_per_epoch):
        before_epoch, before = self.position(completed_step - 1)
        after_epoch, after = self.position(completed_step)
        if after_epoch > before_epoch:
            after = self.packs
        return (
            after * saves_per_epoch // self.packs
            > before * saves_per_epoch // self.packs
        )

    def state(self, completed_step):
        epoch, offset = self.position(completed_step)
        return {
            "version": 1,
            "global_step": completed_step,
            "packs_consumed": epoch * self.packs + offset,
            "packs_per_epoch": self.packs,
            "epochs": self.epochs,
            "data_parallel_size": self.data_world,
            "completed_epochs": epoch,
            "next_pack_in_epoch": offset,
        }

    def summary(self):
        return {
            "anchor_step": self.anchor_step,
            "anchor_packs_consumed": self.consumed,
            "anchor_epoch": self.anchor_epoch + 1,
            "anchor_pack_in_epoch": self.anchor_offset,
            "data_parallel_size": self.data_world,
            "full_epoch_steps": self.full_steps,
            "first_remaining_epoch_steps": self.first_steps,
            "target_global_step": self.target_step,
        }
