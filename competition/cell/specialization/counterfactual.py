"""Calibrate family gates with exact full-model interventions at one token slot."""
import torch
from torch.nn import functional as F
from families import fit_router


@torch.no_grad()
def compare(families, rows, loss, calibrate):
    samples = {i: [] for i in families}
    records = []
    interactions = []
    for row_index, row in enumerate(rows):
        for f in families.values():
            f.mode = "observe"
        baseline = float(loss(row))
        options = {}
        for i, f in families.items():
            eligible, features = f.features
            # Prefer the first supervised prediction, then the nearest causal position.
            positions = eligible.nonzero().flatten()
            if len(positions):
                pos = int(positions[(positions - (len(row[0]) - 1)).abs().argmin()])
                options[i] = (pos, F.normalize(features[pos].float(), dim=0).cpu())
            f.features = None
            f.mode = "slot"
            f.slot = None
        singles = {}
        for i, (pos, x) in options.items():
            f = families[i]
            f.slot = pos
            measured = float(loss(row))
            assert f.applied == 1
            f.slot = None
            delta = baseline - measured
            samples[i].append((x, delta))
            pred = None if calibrate else float(x.cuda() @ f.coef + f.bias)
            records.append(dict(window=row_index, layer=i, slot=pos, delta=delta, prediction=pred))
            singles[i] = delta
        if not calibrate and len(options) >= 2:
            # Predefined pair: earliest and latest eligible layers in the baseline.
            a, b = min(options), max(options)
            for i in (a, b):
                families[i].slot = options[i][0]
            joint = baseline - float(loss(row))
            adhered = all(families[i].applied == 1 for i in (a, b))
            effects = [0, singles[a], singles[b], joint]
            pick = int(singles[a] > 0) + 2 * int(singles[b] > 0)
            interactions.append(dict(window=row_index, layers=[a,b], slots=[options[a][0],options[b][0]],
                                     adhered=adhered, effects=effects, independent=pick,
                                     interaction=joint-singles[a]-singles[b], regret=max(effects)-effects[pick]))
            for i in (a, b):
                families[i].slot = None
    if calibrate:
        for i, f in families.items():
            f.coef, f.bias = fit_router(samples[i], 2048)
    return records, interactions
