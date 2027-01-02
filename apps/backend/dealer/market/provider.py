from ..config import feed, settings
from .store import ReplayStore


def provider(mode=None):
    mode = mode or feed.mode
    if mode == "live":
        from .live import BybitLiveMarketDataProvider
        from ..instruments import SYMBOLS
        return BybitLiveMarketDataProvider(SYMBOLS)
    if mode == "demo":
        return ReplayStore(settings.replay_dir / "demo")
    if mode != "replay":
        raise ValueError("unknown data mode")
    return ReplayStore(settings.replay_dir)
