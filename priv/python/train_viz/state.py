"""The state of a training, kept in memory and put back: what the branches of
`Run.what_if` start from, all from the same point."""
import copy
import random
import sys

__all__ = ["State", "seed_all"]


class State:
    """A copy, in memory, of what a training needs to go on from this point: the
    `state_dict()` of each object given (a model, an optimizer, a scheduler, a gradient
    scaler: anything with `state_dict()` and `load_state_dict()`), and the random
    generators (Python's, NumPy's, PyTorch's on the CPU and on each GPU).

        state = train_viz.State(model=model, optimizer=optimizer, scheduler=scheduler)
        ...                       # train on
        state.restore()           # back to that point, in the same objects

    The copy is as large as the objects' state: on a GPU, the model and the optimizer's
    moments once more.

    >>> class Counter:
    ...     def __init__(self): self.n = 0
    ...     def state_dict(self): return {"n": self.n}
    ...     def load_state_dict(self, d): self.n = d["n"]
    >>> c = Counter()
    >>> state = State(counter=c)
    >>> c.n = 5
    >>> state.restore()
    >>> c.n
    0
    """

    def __init__(self, **objects):
        check(objects)
        self.objects = dict(objects)
        self.saved = {name: _copy(obj.state_dict()) for name, obj in objects.items()}
        self.random = random_state()

    def restore(self, random=True):
        """Puts the objects back as they were, and the random generators unless
        `random=False`."""
        for name, obj in self.objects.items():
            # A copy again: an optimizer keeps the tensors it is given and updates them in
            # place, which would change the copy kept here.
            obj.load_state_dict(_copy(self.saved[name]))
        if random:
            set_random_state(self.random)


def check(objects):
    """Raises unless each object can be kept and put back (without keeping it)."""
    if not objects:
        raise ValueError("State needs the objects to keep: "
                         "State(model=model, optimizer=optimizer)")
    for name, obj in objects.items():
        if not (hasattr(obj, "state_dict") and hasattr(obj, "load_state_dict")):
            raise TypeError(
                "%s: needs state_dict() and load_state_dict() (a model, an optimizer, "
                "a scheduler...), got a %s" % (name, type(obj).__name__)
            )


def seed_all(seed):
    """Seeds Python's, NumPy's and PyTorch's random generators (on every device)."""
    seed = int(seed)
    random.seed(seed)
    np = sys.modules.get("numpy")
    if np is not None:
        np.random.seed(seed % 2**32)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)


def random_state():
    """The state of the random generators that are loaded."""
    s = {"python": random.getstate()}
    np = sys.modules.get("numpy")
    if np is not None:
        s["numpy"] = np.random.get_state()
    torch = sys.modules.get("torch")
    if torch is not None:
        s["torch"] = torch.get_rng_state()
        try:
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                s["cuda"] = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    return s


def set_random_state(s):
    random.setstate(s["python"])
    np = sys.modules.get("numpy")
    if np is not None and "numpy" in s:
        np.random.set_state(s["numpy"])
    torch = sys.modules.get("torch")
    if torch is not None and "torch" in s:
        torch.set_rng_state(s["torch"])
        if "cuda" in s:
            torch.cuda.set_rng_state_all(s["cuda"])


def _copy(x):
    return copy.deepcopy(x)
