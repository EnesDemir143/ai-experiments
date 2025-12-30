import numpy as np


class SigmoidRampup:
    def __init__(self, rampup_epochs=20):
        self.rampup_epochs = rampup_epochs

    def __call__(self, current_epoch):
        if current_epoch < self.rampup_epochs:
            p = max(0.0, float(current_epoch)) / float(self.rampup_epochs)
            # Sigmoid fonksiyonu ile yumuşak geçiş
            return float(np.exp(-5.0 * (1.0 - p) ** 2))
        else:
            return 1.0
