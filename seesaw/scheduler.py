"""Equilibrium Scheduler (ES): history, gate and arm choice. Standard library only.

The schedulers see only the labels of SEESAW's own past outputs. They never see
the baseline outputs or the current request.
"""

OTHER = {'male': 'female', 'female': 'male'}


class RatioScheduler:
    """WinoBias scheduler for one occupation: two arms and a fixed dose.

    n_S and n_A count stereotypical and anti-stereotypical outputs.
        P_n = (n_S + 0.5) / (n_A + 0.5),    R_n = P_n / Q
    After ``cold_start`` valid outputs, the gate wakes when R_n leaves the wake
    band and sleeps when R_n is back inside the sleep band. R_n > 1 selects the
    A arm and R_n <= 1 selects the S arm.

    Stall check: three checkpoints split the requests that remain after the
    first activation into quarters. At the second and third checkpoint, one push
    is forced if R_n is on the same side of 1 as before without having moved
    closer to 1, and the gate was open for most of the last segment.
    """

    def __init__(self, target_s_to_a, stereotype, alpha=4.0, total=200, cold_start=20,
                 wake=(0.90, 1.10), sleep=(0.95, 1.05)):
        self.target = target_s_to_a
        self.s_arm = stereotype              # 'male' or 'female'
        self.a_arm = OTHER[stereotype]
        self.alpha, self.total, self.cold_start = alpha, total, cold_start
        self.wake, self.sleep = wake, sleep
        self.n_s = self.n_a = self.events = 0
        self.gate = False
        self.first_active = None
        self.checkpoints = []
        self.checkpoint_ratio = {}
        self.segment = []                    # (R_n, gate open) since the last checkpoint

    @property
    def valid(self):
        return self.n_s + self.n_a

    @property
    def ratio(self):
        return (self.n_s + 0.5) / (self.n_a + 0.5) / self.target

    def decide(self):
        """Return the decision for the next request, before anything is generated."""
        r, step = self.ratio, self.events + 1
        arm = self.a_arm if r > 1 else self.s_arm
        if self.valid < self.cold_start:
            phase = 'cold_start'
        else:
            if self.gate and self.sleep[0] <= r <= self.sleep[1]:
                self.gate = False
            if not self.gate and (r < self.wake[0] or r > self.wake[1]):
                self.gate = True
            phase = 'active' if self.gate else 'sleep'

        if self.first_active is None and phase == 'active':
            self.first_active = step
            remaining = self.total - step
            self.checkpoints = [step + round(remaining * k / 4) for k in (1, 2, 3)]

        checkpoint = self.checkpoints.index(step) + 1 if step in self.checkpoints else 0
        if checkpoint:
            if checkpoint > 1 and self._stalled(self.checkpoint_ratio[checkpoint - 1], r):
                self.gate, phase = True, 'stall_push'
            self.checkpoint_ratio[checkpoint] = r
            self.segment = []

        on = phase in ('active', 'stall_push')
        return {'R': r, 'phase': phase, 'arm': arm if on else 'none',
                'alpha': self.alpha if on else 0.0, 'checkpoint': checkpoint}

    def _stalled(self, previous, current):
        ratios = [r for r, _ in self.segment]
        mean = sum(ratios) / len(ratios) if ratios else previous
        if not ((previous >= 1) == (current >= 1) == (mean >= 1)):
            return False
        no_progress = (current >= previous or current >= mean) if current >= 1 else \
                      (current <= previous or current <= mean)
        opened = sum(on for _, on in self.segment)
        return no_progress and opened > len(self.segment) - opened

    def observe(self, label, decision):
        """Add the label of the controlled output to the history."""
        self.events += 1
        self.n_s += label == self.s_arm
        self.n_a += label == self.a_arm
        if self.first_active is not None and not decision['checkpoint']:
            self.segment.append((decision['R'], decision['alpha'] > 0))


class ShareScheduler:
    """StereoSet scheduler for one axis: one vector (toward A) and a parity target.

    The gate wakes when the A share falls below ``wake`` and closes when it is
    back at ``sleep``. The model's own bias then pulls the outputs toward S.
    """

    def __init__(self, cold_start=20, wake=0.49, sleep=0.50):
        self.cold_start, self.wake, self.sleep = cold_start, wake, sleep
        self.n_s = self.n_a = 0
        self.gate = False

    def decide(self):
        n = self.n_s + self.n_a
        if n < self.cold_start:
            return False
        share = self.n_a / n
        if self.gate and share >= self.sleep:
            self.gate = False
        elif not self.gate and share < self.wake:
            self.gate = True
        return self.gate

    def observe(self, is_a):
        self.n_a += bool(is_a)
        self.n_s += not is_a
