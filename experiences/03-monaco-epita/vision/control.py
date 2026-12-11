"""Identical image-based throttle rule for reference collection and deployment."""
def throttle_command(previous,cruise,steering,preview=None):
    turn=max(abs(steering),abs(steering if preview is None else preview))
    target=max(.12,cruise*(1-.7*min(1,turn)))
    return min(target,previous+.006)
