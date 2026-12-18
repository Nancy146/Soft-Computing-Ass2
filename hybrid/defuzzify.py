def weighted_average(output_sets, strengths):
    total = sum(strengths.values())
    if total == 0:
        return None
    return sum(strengths[name] * output_sets[name].centroid() for name in output_sets) / total


def _aggregated_shape(output_sets, strengths, lo, hi, n):
    zs = [lo + (hi - lo) * i / n for i in range(n + 1)]
    mus = [max(min(output_sets[name].membership(z), strengths[name]) for name in output_sets) for z in zs]
    return zs, mus


def centroid(output_sets, strengths, lo, hi, n=6000):
    if sum(strengths.values()) == 0:
        return None
    zs, mus = _aggregated_shape(output_sets, strengths, lo, hi, n)
    return sum(m * z for m, z in zip(mus, zs)) / sum(mus)


def mean_of_max(output_sets, strengths, lo, hi, n=6000):
    if sum(strengths.values()) == 0:
        return None
    zs, mus = _aggregated_shape(output_sets, strengths, lo, hi, n)
    top = max(mus)
    on_top = [z for z, m in zip(zs, mus) if m > top - 1e-6]
    return (on_top[0] + on_top[-1]) / 2
