"""Wall-clock timing for LIBERO environment calls without changing observations."""
import time


class TimedEnvironment:
    def __init__(self, env, metrics):
        self.env = env
        self.metrics = metrics

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _call(self, name, *args, **kwargs):
        started = time.perf_counter()
        try:
            return getattr(self.env, name)(*args, **kwargs)
        finally:
            key = f'env_{name}_s'
            self.metrics[key] = self.metrics.get(key, 0.0) + time.perf_counter() - started
            count = f'env_{name}_calls'
            self.metrics[count] = self.metrics.get(count, 0) + 1

    def reset(self, *args, **kwargs):
        return self._call('reset', *args, **kwargs)

    def set_init_state(self, *args, **kwargs):
        return self._call('set_init_state', *args, **kwargs)

    def step(self, *args, **kwargs):
        return self._call('step', *args, **kwargs)

    def close(self):
        return self._call('close')
