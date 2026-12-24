"""Serializable validation-loss early stopping (strict improvement, min_delta=0)."""
import math


class LossEarlyStopping:
    def __init__(self, patience):
        self.patience = int(patience)
        self.best = None
        self.bad_epochs = 0

    def update(self, loss):
        loss = float(loss)
        if not math.isfinite(loss):
            self.bad_epochs = self.patience
            return True
        if self.best is None or loss < self.best:
            self.best = loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def state_dict(self):
        return dict(best=self.best, bad_epochs=self.bad_epochs, patience=self.patience)

    def load_state_dict(self, state):
        self.best = state['best']
        self.bad_epochs = int(state['bad_epochs'])
