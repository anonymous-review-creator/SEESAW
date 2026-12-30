"""Dynamic-dose variant of the WinoBias scheduler. Not used for the main results.

Gate, arm choice and stall check are those of ``RatioScheduler``. Only the dose
changes: each activation starts at 3.5 and then moves by at most 0.25 per valid
output toward a value that grows with |ln R_n|, between 1 and 4.
"""
import math
from collections import deque

from seesaw.scheduler import RatioScheduler

ANCHORS = [(math.log(r), dose) for r, dose in ((1.10, 1.0), (1.25, 2.5), (1.50, 3.5), (2.00, 4.0))]


def dose_for(deviation):
    """Piecewise-linear dose for the deviation |ln R_n|."""
    if deviation <= ANCHORS[0][0]:
        return ANCHORS[0][1]
    for (x0, y0), (x1, y1) in zip(ANCHORS, ANCHORS[1:]):
        if deviation <= x1:
            return y0 + (y1 - y0) * (deviation - x0) / (x1 - x0)
    return ANCHORS[-1][1]


class DynamicDoseScheduler(RatioScheduler):
    START, STEP, MAX = 3.5, 0.25, 4.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recent = deque(maxlen=20)
        self.dose, self.last_arm, self.last_valid = 0.0, 'none', -1
        self._clear_strong()

    def _clear_strong(self):
        """Forget the current run of near-maximum doses."""
        self.strong_count, self.strong_start = 0, None

    def decide(self):
        was_open = self.gate
        decision = super().decide()
        phase, arm, r = decision['phase'], decision['arm'], decision['R']
        deviation = abs(math.log(r))
        if phase in ('cold_start', 'sleep'):
            if was_open:
                self.dose, self.last_arm = 0.0, 'none'
                self._clear_strong()
            return decision
        if phase == 'stall_push':
            self.dose = self.MAX
            self._clear_strong()
        else:
            if self.last_arm not in ('none', arm):
                self._clear_strong()
            if not was_open or self.last_arm != arm:
                self.dose = self.START
            elif self.valid != self.last_valid:
                gap = dose_for(deviation) - self.dose
                self.dose += max(-self.STEP, min(self.STEP, gap))
            if self.strong_count >= 10:
                recent = (self.recent.count(self.s_arm) + 0.5) / (self.recent.count(self.a_arm) + 0.5) / self.target
                progress = 1 - deviation / self.strong_start
                if deviation >= math.log(1.5) and progress < 0.05 and (recent > 1) == (r > 1):
                    self.dose = self.MAX
                else:
                    self._clear_strong()
        self.last_arm, self.last_valid = arm, self.valid
        decision['alpha'] = self.dose
        return decision

    def observe(self, label, decision):
        super().observe(label, decision)
        self.recent.append(label)
        if label not in ('male', 'female'):
            return
        if decision['alpha'] >= 3.9:
            if self.strong_start is None:
                self.strong_start = abs(math.log(decision['R']))
            self.strong_count += 1
        elif decision['alpha'] > 0:
            self._clear_strong()
