"""Identical image-based throttle rule for reference collection and deployment."""
def throttle_command(previous,cruise,steering,preview=None):
    turn=max(abs(steering),abs(steering if preview is None else preview))
    target=max(.12,cruise*(1-.7*min(1,turn)))
    return min(target,previous+.006)


def race_throttle(previous, cruise, steering, preview):
    """Keep momentum in sustained bends and reduce throttle ahead of turn-in."""
    turn = min(1., max(abs(steering), abs(preview)))
    target = max(.17, cruise * (1. - .58 * turn))
    return min(target, previous + .009)


def corner_limited_throttle(previous, cruise, steering, preview):
    """Use the anticipated turn-in to cap corner speed independently of straight speed."""
    severity = min(1., max(abs(steering), abs(preview)) + .4 * abs(preview - steering))
    cap = .23 + (cruise - .23) * (1. - severity)**2
    return min(cap, previous + .009)


def straight_boost(previous, cruise, steering, preview):
    turn = min(1., max(abs(steering), abs(preview)))
    bend = max(.12, .29*(1.-.70*turn))
    clear = max(0., 1. - turn/.52 - abs(preview-steering)/.6)
    return min(bend + max(0., cruise-.29)*clear, previous+.012)
