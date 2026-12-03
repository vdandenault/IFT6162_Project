from importlib.util import find_spec

collect_ignore = ["test_fixed_schedule_replay.py"] if find_spec("core") is None else []
