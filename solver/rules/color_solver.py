# solver/rules/color_solver.py
import numpy as np

def infer_color_mapping(inp, out):
    """
    Coba cari mapping warna dari input ke output secara otomatis.
    Return dict {old_color: new_color} atau None kalau ga ketemu.
    """
    inp = np.asarray(inp)
    out = np.asarray(out)
    if inp.shape != out.shape or inp.ndim != 2 or inp.size == 0:
        return None
    pairs = np.unique(
        np.stack([inp.ravel(), out.ravel()], axis=1), axis=0
    )
    mapping = {}
    for src, tgt in pairs:
        src, tgt = int(src), int(tgt)
        if src in mapping and mapping[src] != tgt:
            return None  # inkonsisten
        mapping[src] = tgt
    return mapping


def _consistent_mapping(pairs):
    """Merge per-pair color mappings, or return None on any conflict.

    A pair that only shows a subset of the colors is still consistent
    with the full mapping; requiring exact dict equality across pairs
    used to reject those tasks.
    """
    merged = {}
    for inp, out in pairs:
        mapping = infer_color_mapping(inp, out)
        if mapping is None:
            return None
        for src, tgt in mapping.items():
            if src in merged and merged[src] != tgt:
                return None
            merged[src] = tgt
    return merged


def apply_color_mapping(grid, mapping):
    """Apply color mapping dict ke grid."""
    g = np.array(grid).copy()
    result = g.copy()
    for src, tgt in mapping.items():
        result[g == src] = tgt
    return result.tolist()


def build_multi_recolor_transforms(train_pairs):
    """
    Cari consistent color mapping di semua training pairs.
    Kalau mapping konsisten di semua pairs, tambah sebagai transform.
    """
    if not train_pairs:
        return {}
    mapping = _consistent_mapping(
        [(pair['input'], pair['output']) for pair in train_pairs]
    )
    if not mapping or not any(k != v for k, v in mapping.items()):
        return {}
    name = 'multi_recolor_' + '_'.join(
        f'{k}to{v}' for k, v in sorted(mapping.items()) if k != v
    )

    def fn(grid, _mapping=dict(mapping)):
        return apply_color_mapping(grid, _mapping)

    return {name: fn}


def build_geometric_plus_color(train_pairs, geom_transforms):
    """
    Coba kombinasi: geometric transform LALU color mapping.
    Ini handle task yang butuh rotate + recolor sekaligus.
    """
    transforms = {}
    if not train_pairs:
        return transforms

    for geom_name, geom_fn in geom_transforms.items():
        # Apply geom ke semua inputs
        try:
            transformed_pairs = []
            for pair in train_pairs:
                t_input = geom_fn(pair['input'])
                transformed_pairs.append({
                    'input' : t_input,
                    'output': pair['output']
                })

            mapping = _consistent_mapping(
                [(p['input'], p['output']) for p in transformed_pairs]
            )
            if mapping and any(k != v for k, v in mapping.items()):
                name = f'{geom_name}+recolor'
                m_copy = dict(mapping)
                g_fn   = geom_fn

                def make_combined(gf, mc):
                    def fn(grid):
                        return apply_color_mapping(gf(grid), mc)
                    return fn

                transforms[name] = make_combined(g_fn, m_copy)

        except Exception:
            continue

    return transforms